"""Stage35b: downstream xuan5 oracle check for Stage35 residual augmentation.

For each validation period we compare:
  base_top20      = stage1 hybrid_w055 `generated_order[:20]`
  augmented_top20 = stage35 `historical_rankings_by_period[period][0]`

We compute pool-level metrics that do not depend on Stage22's full companion
pipeline (front_companion / residual / ret / mingpan), so the comparison
isolates the effect of swapping the candidate pool:

    hits20             - number of actual draws inside the top-20 pool.
    any_hit4 / any_hit5 - whether xuan5 hit4+/hit5 is achievable from the pool.
    oracle_max_hits    - min(5, hits20), best xuan5 ticket inside the pool.
    uniform_p_hit4plus - probability a uniformly random 5-subset of top-20
                         yields >=4 hits. Closed form: sum_{k=4,5}
                         C(hits20,k) * C(20-hits20, 5-k) / C(20, 5).
    uniform_p_hit5     - probability a uniformly random 5-subset hits 5.

This is enough to answer the question the user asked: does the Stage35-
augmented top-20 give the downstream xuan5 policy a strictly better pool?
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from math import comb
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import read_json, write_json

TOP_POOL_SIZE = 20
TICKET_SIZE = 5
DEFAULT_VALIDATION = (
    ROOT
    / "reports"
    / "experiments"
    / "v45_stage34_source_e4_hybrid_20260518"
    / "hybrid_w055"
    / "stage1_lottery_gpt_validation_report.json"
)
DEFAULT_MEMORY = (
    ROOT
    / "reports"
    / "experiments"
    / "v46_residual_candidate_augmentation_20260518"
    / "stage35_residual_candidate_memory.json"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "reports"
    / "experiments"
    / "v47_stage35_downstream_xuan5_20260518"
)


@dataclass(frozen=True)
class Stage35bConfig:
    validation_report: Path
    stage35_memory: Path
    output_dir: Path
    augmented_source_index: int


def run(config: Stage35bConfig) -> dict[str, Any]:
    validation = read_json(config.validation_report)
    memory = read_json(config.stage35_memory)
    events = validation_events(validation)
    aug_by_period = augmented_by_period(memory, config.augmented_source_index)
    rows = []
    skipped = 0
    for event in events:
        period = str(event["period"])
        augmented = aug_by_period.get(period)
        if augmented is None:
            skipped += 1
            continue
        base_top20 = tuple(int(value) for value in event["generated_order"][:TOP_POOL_SIZE])
        aug_top20 = tuple(int(value) for value in augmented[:TOP_POOL_SIZE])
        if len(base_top20) != TOP_POOL_SIZE or len(aug_top20) != TOP_POOL_SIZE:
            skipped += 1
            continue
        actual = frozenset(int(value) for value in event["actual_numbers"])
        rows.append(
            {
                "period": period,
                "base": pool_metrics(base_top20, actual),
                "augmented": pool_metrics(aug_top20, actual),
            }
        )
    summary = summarize(rows)
    payload = {
        "stage": "stage35b_downstream_xuan5",
        "config": report_config(config),
        "event_count": len(rows),
        "skipped_periods": skipped,
        "summary": summary,
        "verdict": verdict(summary),
        "head_examples": rows[:5],
        "tail_examples": rows[-5:],
    }
    write_outputs(payload, config.output_dir)
    return payload


def validation_events(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    events = report.get("recent_examples")
    if not isinstance(events, list):
        raise TypeError("validation report missing list-valued recent_examples")
    return events


def augmented_by_period(memory: Mapping[str, Any], index: int) -> dict[str, Sequence[int]]:
    source_names = memory.get("source_names") or ()
    historical = memory.get("historical_rankings_by_period") or {}
    if not source_names or not isinstance(historical, Mapping):
        raise ValueError("stage35 memory missing source_names or historical_rankings_by_period")
    if not 0 <= index < len(source_names):
        raise ValueError(f"augmented_source_index {index} out of range for {source_names}")
    return {str(period): rankings[index] for period, rankings in historical.items()}


def pool_metrics(pool: Sequence[int], actual: frozenset[int]) -> dict[str, float | int]:
    hits20 = sum(1 for number in pool if number in actual)
    oracle = min(TICKET_SIZE, hits20)
    p_hit4plus = uniform_subset_p_at_least(hits20, ticket=TICKET_SIZE, k=4)
    p_hit5 = uniform_subset_p_at_exactly(hits20, ticket=TICKET_SIZE, k=5)
    return {
        "hits20": hits20,
        "oracle_max_hits": oracle,
        "any_hit4": int(hits20 >= 4),
        "any_hit5": int(hits20 >= 5),
        "uniform_p_hit4plus": round(p_hit4plus, 8),
        "uniform_p_hit5": round(p_hit5, 8),
    }


def uniform_subset_p_at_least(hits: int, *, ticket: int, k: int) -> float:
    total = comb(TOP_POOL_SIZE, ticket)
    if total == 0:
        return 0.0
    accumulated = 0
    for target in range(k, ticket + 1):
        accumulated += comb(hits, target) * comb(TOP_POOL_SIZE - hits, ticket - target)
    return accumulated / total


def uniform_subset_p_at_exactly(hits: int, *, ticket: int, k: int) -> float:
    total = comb(TOP_POOL_SIZE, ticket)
    if total == 0:
        return 0.0
    return comb(hits, k) * comb(TOP_POOL_SIZE - hits, ticket - k) / total


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        raise ValueError("no events after joining stage35 memory with validation report")
    aggregates = {
        "base": empty_aggregate(),
        "augmented": empty_aggregate(),
    }
    for row in rows:
        accumulate(aggregates["base"], row["base"])
        accumulate(aggregates["augmented"], row["augmented"])
    base = finalize(aggregates["base"], n)
    aug = finalize(aggregates["augmented"], n)
    delta = {key: round(aug[key] - base[key], 8) for key in base}
    return {
        "event_count": n,
        "base": base,
        "augmented": aug,
        "delta": delta,
    }


def empty_aggregate() -> dict[str, float]:
    return {
        "hits20_total": 0,
        "oracle_max_hits_total": 0,
        "any_hit4_total": 0,
        "any_hit5_total": 0,
        "uniform_p_hit4plus_total": 0.0,
        "uniform_p_hit5_total": 0.0,
    }


def accumulate(bucket: dict[str, float], metrics: Mapping[str, Any]) -> None:
    bucket["hits20_total"] += int(metrics["hits20"])
    bucket["oracle_max_hits_total"] += int(metrics["oracle_max_hits"])
    bucket["any_hit4_total"] += int(metrics["any_hit4"])
    bucket["any_hit5_total"] += int(metrics["any_hit5"])
    bucket["uniform_p_hit4plus_total"] += float(metrics["uniform_p_hit4plus"])
    bucket["uniform_p_hit5_total"] += float(metrics["uniform_p_hit5"])


def finalize(bucket: Mapping[str, float], n: int) -> dict[str, float]:
    return {
        "hits20_avg": round(bucket["hits20_total"] / n, 6),
        "oracle_max_hits_avg": round(bucket["oracle_max_hits_total"] / n, 6),
        "any_hit4_count": int(bucket["any_hit4_total"]),
        "any_hit5_count": int(bucket["any_hit5_total"]),
        "any_hit4_rate": round(bucket["any_hit4_total"] / n, 6),
        "any_hit5_rate": round(bucket["any_hit5_total"] / n, 6),
        "uniform_p_hit4plus_avg": round(bucket["uniform_p_hit4plus_total"] / n, 8),
        "uniform_p_hit5_avg": round(bucket["uniform_p_hit5_total"] / n, 8),
    }


def verdict(summary: Mapping[str, Any]) -> dict[str, Any]:
    delta = summary["delta"]
    candidate_improves = (
        delta["any_hit5_count"] > 0
        or delta["any_hit4_count"] > 0
        or delta["hits20_avg"] > 0
    )
    uniform_improves = delta["uniform_p_hit4plus_avg"] > 0 or delta["uniform_p_hit5_avg"] > 0
    score = (
        delta["any_hit5_count"] * 1.5
        + delta["any_hit4_count"] * 1.0
        + delta["hits20_avg"] * 1.0
        + delta["uniform_p_hit4plus_avg"] * 250.0
    )
    if candidate_improves and uniform_improves:
        recommendation = "stage36_proceed"
    elif candidate_improves or uniform_improves:
        recommendation = "stage36_proceed_with_caution"
    else:
        recommendation = "stage36_hold"
    return {
        "candidate_pool_improves": candidate_improves,
        "uniform_pick_improves": uniform_improves,
        "downstream_score": round(score, 4),
        "recommendation": recommendation,
    }


def report_config(config: Stage35bConfig) -> dict[str, Any]:
    return {
        "validation_report": str(config.validation_report),
        "stage35_memory": str(config.stage35_memory),
        "augmented_source_index": int(config.augmented_source_index),
        "output_dir": str(config.output_dir),
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage35b_downstream_xuan5_report.json", dict(payload))
    (output_dir / "stage35b_downstream_xuan5_summary.md").write_text(
        markdown_report(payload), encoding="utf-8"
    )


def markdown_report(payload: Mapping[str, Any]) -> str:
    summary = payload["summary"]
    verdict_block = payload["verdict"]
    lines = [
        "# Stage35b downstream xuan5 oracle check",
        "",
        f"event_count = {payload['event_count']}",
        f"skipped_periods = {payload['skipped_periods']}",
        "",
        "## Pool-level metrics",
        "",
        "| metric | base | augmented | delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in (
        "hits20_avg",
        "oracle_max_hits_avg",
        "any_hit4_count",
        "any_hit5_count",
        "any_hit4_rate",
        "any_hit5_rate",
        "uniform_p_hit4plus_avg",
        "uniform_p_hit5_avg",
    ):
        lines.append(
            f"| {key} | {summary['base'][key]} | {summary['augmented'][key]} |"
            f" {summary['delta'][key]} |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- candidate_pool_improves: `{verdict_block['candidate_pool_improves']}`",
            f"- uniform_pick_improves: `{verdict_block['uniform_pick_improves']}`",
            f"- downstream_score: `{verdict_block['downstream_score']}`",
            f"- recommendation: `{verdict_block['recommendation']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> Stage35bConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--stage35-memory", type=Path, default=DEFAULT_MEMORY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--augmented-source-index", type=int, default=0)
    args = parser.parse_args(argv)
    return Stage35bConfig(
        validation_report=args.validation_report,
        stage35_memory=args.stage35_memory,
        output_dir=args.output_dir,
        augmented_source_index=args.augmented_source_index,
    )


def main(argv: list[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(json.dumps(payload["verdict"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
