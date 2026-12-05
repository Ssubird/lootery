"""Stage33b: gpt_data vs e4_hybrid_w055 ceiling diagnosis at the top-5 level.

Stage33's leaderboard ranks decode variants by `summary.avg, summary.ge4,
prefix12.avg, prefix8.avg` - all top-20 / top-12 metrics. The downstream xuan5
ticket policies care about top-5 (raw_top5) and top-8 (front8_top5) instead.

This script compares the two candidate base rankings on the 240 most recent
periods (the Stage24 window):

  - `gpt_data`: Stage11's source-conditioned candidate (Stage22's default
    `--base-model`). Top-5 numbers per period are read from Stage24's
    `raw_top5` policy ticket for that period.

  - `e4_hybrid_w055`: Stage33's leaderboard winner. Top-5 numbers per period
    are read from `generated_order[:5]` in the v45 Stage1 validation report.

For each variant we compute top-5 hit-distribution metrics, then report the
delta. If `gpt_data` strictly dominates `e4_hybrid_w055` on top-5 hit4+, the
entire Stage33 -> Stage34 -> Stage35 chain that builds on `e4_hybrid_w055`
is starting from a weaker base than Stage22 already had.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import read_json, write_json

DEFAULT_STAGE24_ROWS = (
    ROOT
    / "reports"
    / "experiments"
    / "v34_adaptive_policy_sweep_20260517"
    / "stage24_xuan5_policy_rows.json"
)
DEFAULT_E4_HYBRID_VALIDATION = (
    ROOT
    / "reports"
    / "experiments"
    / "v45_stage34_source_e4_hybrid_20260518"
    / "hybrid_w055"
    / "stage1_lottery_gpt_validation_report.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v51_stage33b_ceiling_investigation_20260519"


@dataclass(frozen=True)
class CeilingConfig:
    stage24_rows: Path
    e4_hybrid_validation: Path
    output_dir: Path


def run(config: CeilingConfig) -> dict[str, Any]:
    gpt_data_top5 = load_gpt_data_top5_per_period(config.stage24_rows)
    e4_per_period = load_e4_hybrid_top5_per_period(config.e4_hybrid_validation)
    shared = sorted(set(gpt_data_top5) & set(e4_per_period), key=int)
    if not shared:
        raise ValueError("no shared periods between Stage24 rows and e4_hybrid validation")
    rows = []
    for period in shared:
        gpt_top5 = gpt_data_top5[period]
        e4_top5, actual = e4_per_period[period]
        rows.append(
            {
                "period": period,
                "actual": sorted(actual),
                "gpt_data_top5": list(gpt_top5),
                "e4_hybrid_top5": list(e4_top5),
                "gpt_data_hits5": sum(1 for n in gpt_top5 if n in actual),
                "e4_hybrid_hits5": sum(1 for n in e4_top5 if n in actual),
            }
        )
    summary = aggregate(rows)
    payload = {
        "stage": "stage33b_ceiling_investigation",
        "config": report_config(config),
        "shared_period_count": len(shared),
        "period_range": [shared[0], shared[-1]],
        "summary": summary,
        "verdict": verdict(summary),
        "head_examples": rows[:5],
        "tail_examples": rows[-5:],
    }
    write_outputs(payload, config.output_dir)
    return payload


def load_gpt_data_top5_per_period(path: Path) -> dict[str, tuple[int, ...]]:
    rows = read_json(path)
    if not isinstance(rows, list):
        raise TypeError(f"expected list at {path}")
    out: dict[str, tuple[int, ...]] = {}
    for row in rows:
        if str(row["policy"]) != "raw_top5":
            continue
        period = str(row["period"])
        ticket = tuple(int(value) for value in row["ticket"])
        if len(ticket) != 5:
            raise ValueError(f"raw_top5 ticket at period {period} is not 5 numbers: {ticket}")
        out[period] = ticket
    return out


def load_e4_hybrid_top5_per_period(path: Path) -> dict[str, tuple[tuple[int, ...], frozenset[int]]]:
    data = read_json(path)
    events = data.get("recent_examples")
    if not isinstance(events, list):
        raise TypeError(f"validation report at {path} missing recent_examples")
    out: dict[str, tuple[tuple[int, ...], frozenset[int]]] = {}
    for event in events:
        period = str(event["period"])
        top5 = tuple(int(value) for value in event["generated_order"][:5])
        actual = frozenset(int(value) for value in event["actual_numbers"])
        out[period] = (top5, actual)
    return out


def aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    gpt_metrics = empty_bucket()
    e4_metrics = empty_bucket()
    for row in rows:
        accumulate(gpt_metrics, int(row["gpt_data_hits5"]))
        accumulate(e4_metrics, int(row["e4_hybrid_hits5"]))
    gpt = finalize(gpt_metrics, n)
    e4 = finalize(e4_metrics, n)
    delta = {key: round(gpt[key] - e4[key], 6) for key in gpt}
    return {"gpt_data": gpt, "e4_hybrid_w055": e4, "delta_gpt_vs_e4": delta}


def empty_bucket() -> dict[str, int]:
    return {"hits_sum": 0, "ge1": 0, "ge2": 0, "ge3": 0, "ge4": 0, "ge5": 0}


def accumulate(bucket: dict[str, int], hits: int) -> None:
    bucket["hits_sum"] += hits
    if hits >= 1:
        bucket["ge1"] += 1
    if hits >= 2:
        bucket["ge2"] += 1
    if hits >= 3:
        bucket["ge3"] += 1
    if hits >= 4:
        bucket["ge4"] += 1
    if hits >= 5:
        bucket["ge5"] += 1


def finalize(bucket: Mapping[str, int], n: int) -> dict[str, float]:
    return {
        "avg_hits": round(bucket["hits_sum"] / n, 6),
        "ge1_rate": round(bucket["ge1"] / n, 6),
        "ge2_rate": round(bucket["ge2"] / n, 6),
        "ge3_rate": round(bucket["ge3"] / n, 6),
        "ge4_rate": round(bucket["ge4"] / n, 6),
        "ge5_rate": round(bucket["ge5"] / n, 6),
        "ge3_count": int(bucket["ge3"]),
        "ge4_count": int(bucket["ge4"]),
        "ge5_count": int(bucket["ge5"]),
    }


def verdict(summary: Mapping[str, Any]) -> dict[str, Any]:
    delta = summary["delta_gpt_vs_e4"]
    gpt_better_top5_avg = float(delta["avg_hits"]) > 0
    gpt_better_top5_hit4 = float(delta["ge4_rate"]) > 0
    if gpt_better_top5_avg and gpt_better_top5_hit4:
        recommendation = (
            "gpt_data is the right base for xuan5; Stage33's e4_hybrid_w055 ranking "
            "optimizes top-20 avg at the cost of top-5 hit4+. Recommend rewiring "
            "Stage34/35 residual augmentation on top of gpt_data instead of e4_hybrid."
        )
    elif gpt_better_top5_avg or gpt_better_top5_hit4:
        recommendation = "mixed - investigate further"
    else:
        recommendation = "e4_hybrid_w055 dominates gpt_data at top-5; no rewiring needed"
    return {
        "delta_top5_avg_gpt_vs_e4": float(delta["avg_hits"]),
        "delta_top5_ge4_rate_gpt_vs_e4": float(delta["ge4_rate"]),
        "delta_top5_ge5_rate_gpt_vs_e4": float(delta["ge5_rate"]),
        "gpt_data_dominates_top5": gpt_better_top5_avg and gpt_better_top5_hit4,
        "recommendation": recommendation,
    }


def report_config(config: CeilingConfig) -> dict[str, Any]:
    return {
        "stage24_rows": str(config.stage24_rows),
        "e4_hybrid_validation": str(config.e4_hybrid_validation),
        "output_dir": str(config.output_dir),
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage33b_ceiling_investigation_report.json", dict(payload))
    (output_dir / "stage33b_ceiling_investigation_summary.md").write_text(
        markdown_report(payload), encoding="utf-8"
    )


def markdown_report(payload: Mapping[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Stage33b ceiling investigation: gpt_data vs e4_hybrid_w055 (top-5)",
        "",
        f"shared_period_count: `{payload['shared_period_count']}`",
        f"period_range: `{payload['period_range'][0]} .. {payload['period_range'][1]}`",
        "",
        "## Top-5 hit distribution",
        "",
        "| metric | gpt_data | e4_hybrid_w055 | delta (gpt - e4) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in ("avg_hits", "ge3_rate", "ge4_rate", "ge5_rate", "ge3_count", "ge4_count", "ge5_count"):
        gpt = summary["gpt_data"][key]
        e4 = summary["e4_hybrid_w055"][key]
        delta = summary["delta_gpt_vs_e4"][key]
        lines.append(f"| {key} | {gpt} | {e4} | {delta} |")
    verdict_block = payload["verdict"]
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- delta_top5_avg_gpt_vs_e4: `{verdict_block['delta_top5_avg_gpt_vs_e4']}`",
            f"- delta_top5_ge4_rate_gpt_vs_e4: `{verdict_block['delta_top5_ge4_rate_gpt_vs_e4']}`",
            f"- delta_top5_ge5_rate_gpt_vs_e4: `{verdict_block['delta_top5_ge5_rate_gpt_vs_e4']}`",
            f"- gpt_data_dominates_top5: `{verdict_block['gpt_data_dominates_top5']}`",
            f"- recommendation: `{verdict_block['recommendation']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> CeilingConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage24-rows", type=Path, default=DEFAULT_STAGE24_ROWS)
    parser.add_argument("--e4-hybrid-validation", type=Path, default=DEFAULT_E4_HYBRID_VALIDATION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    return CeilingConfig(
        stage24_rows=args.stage24_rows,
        e4_hybrid_validation=args.e4_hybrid_validation,
        output_dir=args.output_dir,
    )


def main(argv: list[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps({"verdict": payload["verdict"], "shared_period_count": payload["shared_period_count"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
