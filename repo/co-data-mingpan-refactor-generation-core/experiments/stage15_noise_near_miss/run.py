"""Noise, segment, near-miss, and single-ticket risk diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from dataclasses import dataclass
from math import comb
from pathlib import Path
from statistics import mean
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.regime_features import ALL_NUMBERS

STAGE14_PATH = ROOT / "experiments" / "stage14_rank_portfolio" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v24_noise_near_miss_20260516"
SELECTED_MODELS = ("gpt_data", "front8_gate_fill_data", "source_gate", "random_seeded")
NEAR_CUTS = (5, 8, 12, 20)
WINDOWS = (60, 120, 240)
BASE_STAKE = 2.0
DEFAULT_MULTIPLIER = 5
XUAN5_PRIZES = {3: 3.0, 4: 20.0, 5: 1000.0}


@dataclass(frozen=True)
class NoiseConfig:
    config_path: str
    output_dir: Path
    multiplier: int


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def data_quality(config_path: str) -> dict[str, Any]:
    app_config = load_config(config_path)
    raw = read_json(app_config.paths.raw_history)
    predict = read_json(app_config.paths.predict_data)
    if not isinstance(raw, list) or not isinstance(predict, list):
        raise TypeError("raw_history and predict_data must be lists")
    raw_settled = settled_rows(raw)
    predict_settled = settled_rows(predict)
    target = predict[-1]
    return {
        "raw_history": quality_block(raw, expect_target=False),
        "predict_data": quality_block(predict, expect_target=True),
        "settled_counts_match": len(raw_settled) == len(predict_settled),
        "target_period": str(target.get("period")),
        "target_date": str(target.get("date", "")),
        "target_is_blank": not bool(row_numbers(target)),
        "latest_settled_period": str(predict_settled[-1].get("period")),
        "latest_settled_date": str(predict_settled[-1].get("date", "")),
    }


def quality_block(rows: Sequence[Mapping[str, Any]], *, expect_target: bool) -> dict[str, Any]:
    settled = settled_rows(rows)
    periods = [str(row.get("period")) for row in rows]
    issues = []
    for index, row in enumerate(rows):
        numbers = row_numbers(row)
        if not numbers and expect_target and index == len(rows) - 1:
            continue
        issues.extend(row_issues(row, index))
    return {
        "row_count": len(rows),
        "settled_count": len(settled),
        "duplicate_period_count": len(periods) - len(set(periods)),
        "period_monotonic": periods == sorted(periods, key=lambda value: int(value)),
        "issue_count": len(issues),
        "issues": issues[:20],
    }


def row_issues(row: Mapping[str, Any], index: int) -> list[dict[str, Any]]:
    numbers = row_numbers(row)
    issues: list[dict[str, Any]] = []
    period = str(row.get("period"))
    if len(numbers) != 20:
        issues.append({"index": index, "period": period, "issue": "numbers_length", "value": len(numbers)})
    if len(set(numbers)) != len(numbers):
        issues.append({"index": index, "period": period, "issue": "duplicate_numbers"})
    if any(number < 1 or number > 80 for number in numbers):
        issues.append({"index": index, "period": period, "issue": "number_out_of_range"})
    return issues


def build_events(config_path: str) -> list[RankingEvent]:
    stage14 = load_experiment_module(STAGE14_PATH, "stage14_for_stage15")
    config = stage14.parse_args(["--config", config_path, "--output-dir", str(DEFAULT_OUTPUT_DIR / "_stage14_cache")])
    stage11 = stage14.load_experiment_module(stage14.STAGE11_PATH, "stage11_for_stage15")
    gate_config = stage14.build_stage11_config(stage11, config)
    base, _current, diagnostics = stage14.base_events(stage11, gate_config)
    recipes = stage14.recipe_grid()
    rows = [event for name in sorted(base) for event in base[name]]
    rows.extend(stage14.recipe_events(base, recipes))
    rows.extend(random_events(base["gpt_data"]))
    return rows


def random_events(reference: Sequence[RankingEvent]) -> list[RankingEvent]:
    rows = []
    for event in reference:
        ranked = deterministic_random_ranking(event.period)
        rows.append(RankingEvent(event.period, "random_seeded", ranked, event.actual))
    return rows


def deterministic_random_ranking(period: str) -> tuple[int, ...]:
    scored = []
    for number in ALL_NUMBERS:
        digest = hashlib.sha256(f"{period}:{number}:stage15".encode("utf-8")).hexdigest()
        scored.append((digest, number))
    return tuple(number for _digest, number in sorted(scored))


def selected_events(events: Sequence[RankingEvent]) -> list[RankingEvent]:
    return [event for event in events if event.model in SELECTED_MODELS]


def near_miss_reports(events: Sequence[RankingEvent]) -> dict[str, Any]:
    rows = selected_events(events)
    result = {"full": near_miss_summary(rows)}
    for window in WINDOWS:
        result[f"last{window}"] = near_miss_summary(recent_events(rows, window))
    return result


def recent_events(events: Sequence[RankingEvent], window: int) -> list[RankingEvent]:
    periods = sorted({event.period for event in events}, key=int)[-window:]
    keep = set(periods)
    return [event for event in events if event.period in keep]


def near_miss_summary(events: Sequence[RankingEvent]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for model in sorted({event.model for event in events}):
        rows = [event for event in events if event.model == model]
        result[model] = {f"top{cut}": near_cut_summary(rows, cut) for cut in NEAR_CUTS}
    return result


def near_cut_summary(events: Sequence[RankingEvent], cut: int) -> dict[str, Any]:
    exact = []
    expanded_hits = []
    near_anchor_hits = []
    expanded_sizes = []
    for event in events:
        ranking = event.ranked[:cut]
        exact.append(len(set(ranking) & set(event.actual)))
        expanded = neighbor_set(ranking)
        expanded_sizes.append(len(expanded))
        expanded_hits.append(len(expanded & set(event.actual)))
        near_anchor_hits.append(count_near_anchor_hits(ranking, event.actual))
    return {
        "n": len(events),
        "exact_avg": rounded_mean(exact),
        "neighbor_expanded_avg": rounded_mean(expanded_hits),
        "near_anchor_avg": rounded_mean(near_anchor_hits),
        "expanded_size_avg": rounded_mean(expanded_sizes),
        "near_anchor_ge1_rate": rounded_rate(value >= 1 for value in near_anchor_hits),
        "near_anchor_ge2_rate": rounded_rate(value >= 2 for value in near_anchor_hits),
    }


def neighbor_set(numbers: Sequence[int]) -> set[int]:
    result: set[int] = set()
    for number in numbers:
        value = int(number)
        for candidate in (value - 1, value, value + 1):
            if 1 <= candidate <= 80:
                result.add(candidate)
    return result


def count_near_anchor_hits(ranking: Sequence[int], actual: frozenset[int]) -> int:
    count = 0
    actual_set = set(actual)
    for number in ranking:
        value = int(number)
        if value in actual_set:
            continue
        if (value - 1 in actual_set) or (value + 1 in actual_set):
            count += 1
    return count


def ticket_reports(events: Sequence[RankingEvent], multiplier: int) -> dict[str, Any]:
    rows = selected_events(events)
    result = {"full": ticket_summary(rows, multiplier)}
    for window in WINDOWS:
        result[f"last{window}"] = ticket_summary(recent_events(rows, window), multiplier)
    return result


def ticket_summary(events: Sequence[RankingEvent], multiplier: int) -> dict[str, Any]:
    result = {}
    for model in sorted({event.model for event in events}):
        rows = [event for event in events if event.model == model]
        result[model] = one_ticket_roi(rows, multiplier)
    return result


def one_ticket_roi(events: Sequence[RankingEvent], multiplier: int) -> dict[str, Any]:
    stake = BASE_STAKE * multiplier
    nets = []
    hit_values = []
    for event in events:
        hits = len(set(event.ranked[:5]) & set(event.actual))
        hit_values.append(hits)
        prize = XUAN5_PRIZES.get(hits, 0.0) * multiplier
        nets.append(prize - stake)
    total_stake = stake * len(events)
    gross = sum(net + stake for net in nets)
    return {
        "period_count": len(events),
        "stake": round(total_stake, 4),
        "gross_prize": round(gross, 4),
        "net_profit": round(sum(nets), 4),
        "roi": round(sum(nets) / total_stake, 6) if total_stake else 0.0,
        "hit5_count": sum(value == 5 for value in hit_values),
        "hit4_count": sum(value == 4 for value in hit_values),
        "hit3_count": sum(value == 3 for value in hit_values),
        "positive_periods": sum(net > 0 for net in nets),
    }


def theoretical_xuan5(multiplier: int) -> dict[str, Any]:
    total = comb(80, 5)
    probabilities = {hits: hit_probability(hits, total) for hits in range(6)}
    expected_gross_base = sum(XUAN5_PRIZES.get(hits, 0.0) * probability for hits, probability in probabilities.items())
    stake = BASE_STAKE * multiplier
    gross = expected_gross_base * multiplier
    hit5_probability = probabilities[5]
    return {
        "probabilities": {f"hit{hits}": round(probability, 8) for hits, probability in probabilities.items()},
        "expected_gross_per_bet": round(gross, 6),
        "expected_net_per_bet": round(gross - stake, 6),
        "expected_roi": round((gross - stake) / stake, 6),
        "hit5_expected_periods": round(1.0 / hit5_probability, 4),
        "hit5_probability_365_bets": round(1.0 - (1.0 - hit5_probability) ** 365, 6),
    }


def hit_probability(hits: int, total: int) -> float:
    if hits < 0 or hits > 5:
        return 0.0
    return comb(20, hits) * comb(60, 5 - hits) / total


def segment_drift_report(events: Sequence[RankingEvent]) -> dict[str, Any]:
    rows = [event for event in selected_events(events) if event.model != "random_seeded"]
    result = {}
    for model in sorted({event.model for event in rows}):
        model_rows = sorted((event for event in rows if event.model == model), key=lambda event: int(event.period))
        result[model] = segments(model_rows, segment_size=60)
    return result


def segments(events: Sequence[RankingEvent], segment_size: int) -> list[dict[str, Any]]:
    rows = []
    for start in range(0, len(events), segment_size):
        segment = events[start : start + segment_size]
        if not segment:
            continue
        rows.append(
            {
                "first_period": segment[0].period,
                "last_period": segment[-1].period,
                "count": len(segment),
                "top5": hit_avg(segment, 5),
                "top8": hit_avg(segment, 8),
                "top12": hit_avg(segment, 12),
                "top20": hit_avg(segment, 20),
            }
        )
    return rows


def hit_avg(events: Sequence[RankingEvent], cut: int) -> float:
    return rounded_mean([len(set(event.ranked[:cut]) & set(event.actual)) for event in events])


def rounded_mean(values: Sequence[float]) -> float:
    return round(mean(values), 4) if values else 0.0


def rounded_rate(values: Sequence[bool]) -> float:
    rows = list(values)
    return round(sum(rows) / len(rows), 4) if rows else 0.0


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage15 Noise And Near-Miss Diagnostics", ""]
    lines.extend(data_quality_markdown(payload["data_quality"]))
    lines.extend(["", "## Xuan5 Theory", ""])
    theory = payload["xuan5_theory"]
    lines.append(f"- hit5 expected periods: {theory['hit5_expected_periods']}")
    lines.append(f"- hit5 probability in 365 bets: {theory['hit5_probability_365_bets']}")
    lines.append(f"- expected ROI: {theory['expected_roi']}")
    lines.extend(["", "## Near Miss Last240", ""])
    lines.extend(near_markdown(payload["near_miss"]["last240"]))
    lines.extend(["", "## One Top5 Ticket Last240", ""])
    lines.extend(ticket_markdown(payload["one_ticket_roi"]["last240"]))
    lines.extend(["", "## Segment Drift", ""])
    lines.extend(segment_markdown(payload["segment_drift"]))
    return "\n".join(lines).rstrip() + "\n"


def data_quality_markdown(quality: Mapping[str, Any]) -> list[str]:
    return [
        "## Data Quality",
        "",
        f"- raw rows: {quality['raw_history']['row_count']} / issues={quality['raw_history']['issue_count']}",
        f"- predict rows: {quality['predict_data']['row_count']} / issues={quality['predict_data']['issue_count']}",
        f"- settled counts match: {quality['settled_counts_match']}",
        f"- target: {quality['target_period']} / {quality['target_date']} / blank={quality['target_is_blank']}",
        f"- latest settled: {quality['latest_settled_period']} / {quality['latest_settled_date']}",
    ]


def near_markdown(rows: Mapping[str, Any]) -> list[str]:
    lines = ["| model | top5 exact | top5 near-anchor | top5 near>=1 | top8 exact | top8 near-anchor |", "|---|---:|---:|---:|---:|---:|"]
    for model in SELECTED_MODELS:
        row5 = rows[model]["top5"]
        row8 = rows[model]["top8"]
        lines.append(
            f"| {model} | {row5['exact_avg']} | {row5['near_anchor_avg']} | {row5['near_anchor_ge1_rate']} | "
            f"{row8['exact_avg']} | {row8['near_anchor_avg']} |"
        )
    return lines


def ticket_markdown(rows: Mapping[str, Any]) -> list[str]:
    lines = ["| model | ROI | net | hit5 | hit4 | hit3 | positive |", "|---|---:|---:|---:|---:|---:|---:|"]
    for model in SELECTED_MODELS:
        row = rows[model]
        lines.append(f"| {model} | {row['roi']} | {row['net_profit']} | {row['hit5_count']} | {row['hit4_count']} | {row['hit3_count']} | {row['positive_periods']} |")
    return lines


def segment_markdown(rows: Mapping[str, Any]) -> list[str]:
    lines = ["| model | segment | top5 | top8 | top12 | top20 |", "|---|---|---:|---:|---:|---:|"]
    for model, segments_rows in rows.items():
        for segment in segments_rows:
            label = f"{segment['first_period']}-{segment['last_period']}"
            lines.append(f"| {model} | {label} | {segment['top5']} | {segment['top8']} | {segment['top12']} | {segment['top20']} |")
    return lines


def run(config: NoiseConfig) -> dict[str, Any]:
    events = build_events(config.config_path)
    payload = {
        "config": {"config": config.config_path, "multiplier": config.multiplier},
        "data_quality": data_quality(config.config_path),
        "xuan5_theory": theoretical_xuan5(config.multiplier),
        "near_miss": near_miss_reports(events),
        "one_ticket_roi": ticket_reports(events, config.multiplier),
        "segment_drift": segment_drift_report(events),
    }
    write_outputs(payload, config.output_dir)
    return payload


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage15_noise_near_miss_report.json", dict(payload))
    (output_dir / "stage15_noise_near_miss_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> NoiseConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--multiplier", type=int, default=DEFAULT_MULTIPLIER)
    args = parser.parse_args(argv)
    return NoiseConfig(config_path=args.config, output_dir=args.output_dir, multiplier=args.multiplier)


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
