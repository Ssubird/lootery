"""Evaluate fusion between LotteryGPT generations and project source lines.

DEPRECATED: source-line gating now ships through stage11_source_gate +
stage12_learned_source_gate, and the regime layer through
stage27_regime_detector_v2. This stage is kept for historical reproduction
only and is not exercised by the main pipeline.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.lottery_gpt import build_gpt_dataset, encode_prompt, generate_next_draw, load_checkpoint
from co_data_mingpan.sources.source_set import build_source_set

DEFAULT_SOURCE_NAMES = (
    "mingpan_line",
    "data_line",
    "fusion_line",
    "residual_attention_line",
    "residual_attention_reference",
    "codex_target20",
    "codex_pool_quant",
    "codex_pool_super",
    "codex_pool_cold",
)
ALL_NUMBERS = tuple(range(1, 81))


def rank_scores(ranking: Sequence[int], base: float = 1.0) -> dict[int, float]:
    scores = {number: 0.0 for number in ALL_NUMBERS}
    size = max(1, len(ranking))
    for index, number in enumerate(ranking, start=1):
        if 1 <= int(number) <= 80:
            scores[int(number)] += base * (size - index + 1) / size
    return scores


def fused_ranking(weighted_rankings: Sequence[tuple[Sequence[int], float]]) -> tuple[int, ...]:
    scores = {number: 0.0 for number in ALL_NUMBERS}
    for ranking, weight in weighted_rankings:
        for number, value in rank_scores(ranking, weight).items():
            scores[number] += value
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (-scores[number], number)))


def recent_source_weights(
    events_by_name_period: Mapping[tuple[str, str], RankingEvent],
    source_names: Sequence[str],
    period: str,
    train_periods: Sequence[str],
    *,
    window: int,
    cut: int,
    temperature: float,
) -> dict[str, float]:
    recent = [item for item in train_periods if int(item) < int(period)][-window:]
    raw: dict[str, float] = {}
    for name in source_names:
        hits = []
        for recent_period in recent:
            event = events_by_name_period.get((name, recent_period))
            if event:
                hits.append(len(set(event.ranked[:cut]) & set(event.actual)))
        raw[name] = sum(hits) / len(hits) if hits else 0.0
    return softmax_weights(raw, temperature)


def softmax_weights(raw: Mapping[str, float], temperature: float) -> dict[str, float]:
    import math

    if not raw:
        return {}
    temp = max(float(temperature), 1e-6)
    high = max(raw.values())
    exp = {name: math.exp((value - high) / temp) for name, value in raw.items()}
    total = sum(exp.values())
    return {name: value / total for name, value in exp.items()}


def build_gpt_events(
    rows: Sequence[Mapping[str, Any]],
    checkpoint: Path,
    validation_fraction: float,
    temperature: float,
    top_k: int,
    validation_tail_limit: int | None,
) -> list[RankingEvent]:
    model, history = load_checkpoint(checkpoint)
    dataset = build_gpt_dataset(rows, model.config)
    train_size = int(history.get("train_size") or len(dataset) - max(1, int(round(len(dataset) * validation_fraction))))
    start_index = train_size
    if validation_tail_limit is not None:
        start_index = max(train_size, len(dataset) - int(validation_tail_limit))
    settled = settled_rows(rows)
    events: list[RankingEvent] = []
    for sample_index in range(start_index, len(dataset)):
        target_index = model.config.context_draws + sample_index
        context_rows = settled[target_index - model.config.context_draws : target_index]
        prompt = encode_prompt([row_numbers(row) for row in context_rows])
        generated = generate_next_draw(
            model,
            prompt,
            seed=model.config.seed + sample_index,
            temperature=temperature,
            top_k=top_k,
        )
        actual = frozenset(row_numbers(settled[target_index]))
        events.append(
            RankingEvent(
                period=str(settled[target_index]["period"]),
                model="lottery_gpt",
                ranked=tuple(generated["generated_order"]),
                actual=actual,
            )
        )
    return events


def source_events_by_period(source_set, source_names: Sequence[str]) -> dict[tuple[str, str], RankingEvent]:
    result: dict[tuple[str, str], RankingEvent] = {}
    keep = set(source_names)
    for source in source_set.historical:
        if source.name not in keep or not source.actual_numbers:
            continue
        result[(source.name, source.period)] = RankingEvent(source.period, source.name, source.ranked_numbers, source.actual_numbers)
    return result


def build_fusion_events(
    gpt_events: Sequence[RankingEvent],
    source_lookup: Mapping[tuple[str, str], RankingEvent],
    source_names: Sequence[str],
    source_weight: float,
    dynamic_window: int,
    dynamic_cut: int,
    dynamic_temperature: float,
) -> list[RankingEvent]:
    periods = sorted({period for _, period in source_lookup}, key=int)
    events: list[RankingEvent] = []
    for gpt_event in gpt_events:
        period = gpt_event.period
        available = [name for name in source_names if (name, period) in source_lookup]
        if not available:
            continue
        equal_rankings = [(gpt_event.ranked, 1.0)]
        equal_rankings.extend((source_lookup[(name, period)].ranked, source_weight) for name in available)
        events.append(RankingEvent(period, "fusion_equal_sources_gpt", fused_ranking(equal_rankings), gpt_event.actual))

        dynamic = recent_source_weights(
            source_lookup,
            available,
            period,
            periods,
            window=dynamic_window,
            cut=dynamic_cut,
            temperature=dynamic_temperature,
        )
        dynamic_rankings = [(gpt_event.ranked, 1.0)]
        dynamic_rankings.extend((source_lookup[(name, period)].ranked, source_weight * dynamic[name]) for name in available)
        events.append(RankingEvent(period, "fusion_dynamic_sources_gpt", fused_ranking(dynamic_rankings), gpt_event.actual))
    return events


def current_prediction(
    rows: Sequence[Mapping[str, Any]],
    checkpoint: Path,
    source_set,
    source_names: Sequence[str],
    temperature: float,
    top_k: int,
    source_weight: float,
) -> dict[str, Any]:
    model, _ = load_checkpoint(checkpoint)
    settled = settled_rows(rows)
    prompt_rows = settled[-model.config.context_draws :]
    prompt = encode_prompt([row_numbers(row) for row in prompt_rows])
    generated = generate_next_draw(model, prompt, seed=model.config.seed, temperature=temperature, top_k=top_k)
    by_name = source_set.by_name()
    available = [name for name in source_names if name in by_name]
    rankings = [(generated["generated_order"], 1.0)]
    rankings.extend((by_name[name].ranked_numbers, source_weight) for name in available)
    fused = fused_ranking(rankings)
    return {
        "gpt_generated_order": list(generated["generated_order"]),
        "fused_top5": list(fused[:5]),
        "fused_top8": list(fused[:8]),
        "fused_top12": list(fused[:12]),
        "fused_top20": list(fused[:20]),
        "source_names": available,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    rows = read_json(config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    source_names = tuple(args.source_names.split(",") if args.source_names else DEFAULT_SOURCE_NAMES)
    source_set = build_source_set(config)
    source_lookup = source_events_by_period(source_set, source_names)
    gpt_events = build_gpt_events(
        rows,
        args.checkpoint,
        args.validation_fraction,
        args.temperature,
        args.top_k,
        args.validation_tail_limit,
    )
    events = list(gpt_events)
    events.extend(source_lookup[key] for key in sorted(source_lookup, key=lambda item: (int(item[1]), item[0])) if key[1] in {event.period for event in gpt_events})
    events.extend(
        build_fusion_events(
            gpt_events,
            source_lookup,
            source_names,
            args.source_weight,
            args.dynamic_window,
            args.dynamic_cut,
            args.dynamic_temperature,
        )
    )
    report = ranking_report(events, cuts=(5, 8, 12, 20), window=None, baseline_name=None)
    report["config"] = {
        "checkpoint": str(args.checkpoint),
        "temperature": args.temperature,
        "top_k": args.top_k,
        "source_weight": args.source_weight,
        "dynamic_window": args.dynamic_window,
        "dynamic_cut": args.dynamic_cut,
        "dynamic_temperature": args.dynamic_temperature,
        "source_names": list(source_names),
        "validation_tail_limit": args.validation_tail_limit,
    }
    report["current_prediction"] = current_prediction(
        rows,
        args.checkpoint,
        source_set,
        source_names,
        args.temperature,
        args.top_k,
        args.source_weight,
    )
    write_json(args.output, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "experiments" / "stage5_source_gpt_fusion" / "source_gpt_fusion_report.json")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-tail-limit", type=int)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--source-weight", type=float, default=0.75)
    parser.add_argument("--dynamic-window", type=int, default=40)
    parser.add_argument("--dynamic-cut", type=int, default=12)
    parser.add_argument("--dynamic-temperature", type=float, default=0.35)
    parser.add_argument("--source-names", default=",".join(DEFAULT_SOURCE_NAMES))
    args = parser.parse_args(argv)
    report = run(args)
    print(json.dumps({"output": str(args.output), "summary": report["summary"], "current_prediction": report["current_prediction"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
