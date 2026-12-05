"""Evaluate short-regime + source-conditioned reranking over LotteryGPT output.

DEPRECATED: the regime-detection responsibility now lives in
stage27_regime_detector_v2, and source-conditioned reranking moved into
stage11_source_gate / stage12_learned_source_gate. This stage is kept for
historical reproduction only.

This stage is deliberately lightweight: it does not retrain the model.  It tests
whether short-horizon volatility features and mingpan/data/fusion/residual source
rankings add value under contiguous walk-forward validation.
"""

from __future__ import annotations

import argparse
import json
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
from co_data_mingpan.models.regime_features import RegimeFeatureConfig, RegimeRerankWeights, regime_rerank
from co_data_mingpan.models.source_conditioning import DEFAULT_CONDITIONING_SOURCES, current_source_rankings, source_coverage_report, source_rankings_by_period
from co_data_mingpan.sources.source_set import build_source_set


def parse_source_names(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_CONDITIONING_SOURCES
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def source_prompt_for_checkpoint(
    model,
    history: Mapping[str, Any],
    source_rankings: Sequence[Sequence[int]] | None,
    *,
    source_top_k: int,
) -> tuple[Sequence[Sequence[int]] | None, str]:
    if not source_rankings:
        return None, "no_source_rankings"
    if not history.get("source_conditioning"):
        return None, "checkpoint_not_source_conditioned"
    required = 1 + model.config.context_draws * 22 + len(source_rankings) * (source_top_k + 2) + 1 + model.config.target_size + 1
    if model.config.block_size < required:
        raise RuntimeError(f"source-conditioned checkpoint block_size={model.config.block_size} is smaller than required={required}")
    return source_rankings, "included"


def build_events(
    *,
    rows: Sequence[Mapping[str, Any]],
    checkpoint: Path,
    source_mapping: Mapping[str, Sequence[Sequence[int]]],
    source_top_k: int,
    validation_fraction: float,
    validation_tail_limit: int | None,
    temperature: float,
    top_k: int,
    top_p: float,
    regime_config: RegimeFeatureConfig,
    weights: RegimeRerankWeights,
) -> tuple[list[RankingEvent], list[dict[str, Any]]]:
    model, history = load_checkpoint(checkpoint)
    dataset = build_gpt_dataset(rows, model.config)
    train_size = int(history.get("train_size") or len(dataset) - max(1, int(round(len(dataset) * validation_fraction))))
    start_index = train_size
    if validation_tail_limit is not None:
        start_index = max(train_size, len(dataset) - int(validation_tail_limit))
    settled = settled_rows(rows)
    events: list[RankingEvent] = []
    diagnostics: list[dict[str, Any]] = []
    for sample_index in range(start_index, len(dataset)):
        target_index = model.config.context_draws + sample_index
        period = str(settled[target_index].get("period"))
        context_rows = settled[target_index - model.config.context_draws : target_index]
        history_draws = [row_numbers(row) for row in settled[:target_index]]
        source_rankings = source_mapping.get(period)
        prompt_sources, source_prompt_status = source_prompt_for_checkpoint(
            model,
            history,
            source_rankings,
            source_top_k=source_top_k,
        )
        prompt = encode_prompt(
            [row_numbers(row) for row in context_rows],
            source_rankings=prompt_sources,
            source_top_k=source_top_k,
        )
        generated = generate_next_draw(
            model,
            prompt,
            seed=model.config.seed + sample_index,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        gpt_ranked = tuple(generated["generated_order"])
        actual = frozenset(row_numbers(settled[target_index]))
        reranked, diag = regime_rerank(
            gpt_ranked,
            history_draws,
            source_rankings=source_rankings,
            config=regime_config,
            weights=weights,
        )
        events.append(RankingEvent(period, "lottery_gpt", gpt_ranked, actual))
        events.append(RankingEvent(period, "regime_source_gpt", reranked, actual))
        diagnostics.append({"period": period, **diag, "source_count": len(source_rankings or ()), "source_prompt_status": source_prompt_status})
    return events, diagnostics


def current_prediction(
    *,
    rows: Sequence[Mapping[str, Any]],
    checkpoint: Path,
    current_sources: Sequence[Sequence[int]] | None,
    source_top_k: int,
    temperature: float,
    top_k: int,
    top_p: float,
    regime_config: RegimeFeatureConfig,
    weights: RegimeRerankWeights,
) -> dict[str, Any]:
    model, history = load_checkpoint(checkpoint)
    settled = settled_rows(rows)
    context_rows = settled[-model.config.context_draws :]
    history_draws = [row_numbers(row) for row in settled]
    prompt_sources, source_prompt_status = source_prompt_for_checkpoint(
        model,
        history,
        current_sources,
        source_top_k=source_top_k,
    )
    prompt = encode_prompt(
        [row_numbers(row) for row in context_rows],
        source_rankings=prompt_sources,
        source_top_k=source_top_k,
    )
    generated = generate_next_draw(model, prompt, seed=model.config.seed, temperature=temperature, top_k=top_k, top_p=top_p)
    reranked, diagnostics = regime_rerank(
        tuple(generated["generated_order"]),
        history_draws,
        source_rankings=current_sources,
        config=regime_config,
        weights=weights,
    )
    return {
        "gpt_top20": list(generated["generated_order"][:20]),
        "regime_source_top5": list(reranked[:5]),
        "regime_source_top8": list(reranked[:8]),
        "regime_source_top12": list(reranked[:12]),
        "regime_source_top20": list(reranked[:20]),
        "diagnostics": diagnostics,
        "source_count": len(current_sources or ()),
        "source_prompt_status": source_prompt_status,
        "input_periods": [str(row.get("period")) for row in context_rows],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    rows = read_json(config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    source_names = parse_source_names(args.source_names)
    source_set = build_source_set(config)
    source_mapping = source_rankings_by_period(source_set.historical, source_names, top_k=args.source_top_k)
    regime_config = RegimeFeatureConfig(
        short_window=args.short_window,
        medium_window=args.medium_window,
        long_window=args.long_window,
        half_life=args.half_life,
        source_cut=args.source_top_k,
    )
    weights = RegimeRerankWeights(
        base=args.base_weight,
        source=args.source_weight,
        short_momentum=args.short_momentum_weight,
        mean_reversion=args.mean_reversion_weight,
        omission=args.omission_weight,
        zone_balance=args.zone_balance_weight,
        last_draw_neighbor=args.last_draw_neighbor_weight,
    )
    events, diagnostics = build_events(
        rows=rows,
        checkpoint=args.checkpoint,
        source_mapping=source_mapping,
        source_top_k=args.source_top_k,
        validation_fraction=args.validation_fraction,
        validation_tail_limit=args.validation_tail_limit,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        regime_config=regime_config,
        weights=weights,
    )
    reports = {
        "full": ranking_report(events, cuts=(5, 8, 12, 20), baseline_name="lottery_gpt"),
        "last60": ranking_report(events, cuts=(5, 8, 12, 20), window=60, baseline_name="lottery_gpt"),
        "last120": ranking_report(events, cuts=(5, 8, 12, 20), window=120, baseline_name="lottery_gpt"),
        "last240": ranking_report(events, cuts=(5, 8, 12, 20), window=240, baseline_name="lottery_gpt"),
    }
    payload = {
        "config": {
            "checkpoint": str(args.checkpoint),
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "validation_fraction": args.validation_fraction,
            "validation_tail_limit": args.validation_tail_limit,
            "source_names": list(source_names),
            "source_top_k": args.source_top_k,
            "regime_config": regime_config.__dict__,
            "weights": weights.__dict__,
        },
        "source_coverage": source_coverage_report(source_mapping, [event.period for event in events if event.model == "lottery_gpt"]),
        "reports": reports,
        "diagnostics_recent": diagnostics[-20:],
        "current_prediction": current_prediction(
            rows=rows,
            checkpoint=args.checkpoint,
            current_sources=current_source_rankings(source_set, source_names, top_k=args.source_top_k),
            source_top_k=args.source_top_k,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            regime_config=regime_config,
            weights=weights,
        ),
    }
    write_json(args.output, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "experiments" / "stage6_regime_source_gpt" / "regime_source_gpt_report.json")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-tail-limit", type=int)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--source-names", default=",".join(DEFAULT_CONDITIONING_SOURCES))
    parser.add_argument("--source-top-k", type=int, default=20)
    parser.add_argument("--short-window", type=int, default=12)
    parser.add_argument("--medium-window", type=int, default=36)
    parser.add_argument("--long-window", type=int, default=120)
    parser.add_argument("--half-life", type=float, default=18.0)
    parser.add_argument("--base-weight", type=float, default=1.0)
    parser.add_argument("--source-weight", type=float, default=1.25)
    parser.add_argument("--short-momentum-weight", type=float, default=0.30)
    parser.add_argument("--mean-reversion-weight", type=float, default=0.20)
    parser.add_argument("--omission-weight", type=float, default=0.15)
    parser.add_argument("--zone-balance-weight", type=float, default=0.12)
    parser.add_argument("--last-draw-neighbor-weight", type=float, default=0.05)
    args = parser.parse_args(argv)
    print(json.dumps(run(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
