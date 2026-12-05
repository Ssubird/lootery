"""Stage74 - attribution of numbers changed from the mainline pools."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage73_positive_rerank_optimizer import run as stage73

FOCUS_PLANS = (
    "kill_main",
    "kill_pair_after10",
    "kill_organic_purchase_after10",
    "kill_pair_organic_blend_after10",
    "kill_pairwise_after10",
    "kill_pointwise_after10",
)
POOL_SIZES = (12, 20, 30, 40)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v108_stage74_diff_number_attribution_20260527"


@dataclass(frozen=True)
class Stage74Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


def run(config: Stage74Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    split = int(len(records) * stage73.TRAIN_FRACTION)
    cache = stage73.stage69.OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    bundle = stage73._train_rankers(records[:split], cache)
    test_records = records[split:]
    plans = stage73._plan_matrix(test_records, cache, bundle)
    attribution = _attribution(test_records, plans)
    payload = {
        "stage": "stage74_diff_number_attribution",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "pool_gains_should_be_explained_by_added_numbers_beating_removed_mainline_numbers",
        "config": _config_payload(config),
        "period_count": len(records),
        "train_periods": split,
        "test_periods": len(test_records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "diff_attribution": attribution,
        "forward_diff": _forward_diff(config.live_forecast_path, history_rows, cache, bundle),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage74Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "baseline": "baseline_main",
        "pool_sizes": list(POOL_SIZES),
    }


def _attribution(
    records: Sequence[stage61.Record],
    plans: Mapping[str, Sequence[stage73.Plan]],
) -> dict[str, Any]:
    rows = []
    baseline = plans["baseline_main"]
    for plan_name in FOCUS_PLANS:
        for size in POOL_SIZES:
            rows.append(_plan_pool_attribution(records, baseline, plans[plan_name], plan_name, size))
    return {
        "by_plan_pool": rows,
        "top_positive_net": sorted(rows, key=lambda row: (-float(row["avg_net_hits"]), row["key"]))[:12],
        "top_added_hit_rate": sorted(rows, key=lambda row: (-float(row["added_hit_rate"]), row["key"]))[:12],
        "top_removed_hit_rate": sorted(rows, key=lambda row: (float(row["removed_hit_rate"]), row["key"]))[:12],
    }


def _plan_pool_attribution(
    records: Sequence[stage61.Record],
    baseline: Sequence[stage73.Plan],
    candidate: Sequence[stage73.Plan],
    plan_name: str,
    size: int,
) -> dict[str, Any]:
    rows = [_diff_row(row, base.ranking[:size], plan.ranking[:size]) for row, base, plan in zip(records, baseline, candidate)]
    return _summarize_rows(rows, plan_name, size)


def _diff_row(row: stage61.Record, baseline_pool: Sequence[int], candidate_pool: Sequence[int]) -> dict[str, int]:
    baseline_set = set(baseline_pool)
    candidate_set = set(candidate_pool)
    added = candidate_set - baseline_set
    removed = baseline_set - candidate_set
    return {
        "added_count": len(added),
        "removed_count": len(removed),
        "added_hits": len(added & row.actual),
        "removed_hits": len(removed & row.actual),
    }


def _summarize_rows(rows: Sequence[Mapping[str, int]], plan_name: str, size: int) -> dict[str, Any]:
    added_count = sum(row["added_count"] for row in rows)
    removed_count = sum(row["removed_count"] for row in rows)
    added_hits = sum(row["added_hits"] for row in rows)
    removed_hits = sum(row["removed_hits"] for row in rows)
    net_hits = [row["added_hits"] - row["removed_hits"] for row in rows]
    return {
        "key": f"{plan_name}::pool{size}",
        "plan": plan_name,
        "pool_size": size,
        "period_count": len(rows),
        "avg_changed_count": round(stage61._mean([float(row["added_count"]) for row in rows]), 6),
        "avg_added_hits": round(stage61._mean([float(row["added_hits"]) for row in rows]), 6),
        "avg_removed_hits": round(stage61._mean([float(row["removed_hits"]) for row in rows]), 6),
        "avg_net_hits": round(stage61._mean([float(value) for value in net_hits]), 6),
        "added_hit_rate": _ratio(added_hits, added_count),
        "removed_hit_rate": _ratio(removed_hits, removed_count),
        "net_positive_periods": sum(value > 0 for value in net_hits),
        "net_negative_periods": sum(value < 0 for value in net_hits),
        "net_equal_periods": sum(value == 0 for value in net_hits),
    }


def _ratio(numerator: int, denominator: int) -> float:
    return round(float(numerator) / float(denominator), 6) if denominator else 0.0


def _forward_diff(
    live_path: Path,
    history_rows: Sequence[stage61.Draw],
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = stage73.stage71._forward_record(live, history_rows)
    index = len(history_rows)
    baseline = stage73._build_plan("baseline_main", row, cache, bundle, index_override=index)
    out = {}
    for plan_name in FOCUS_PLANS:
        plan = stage73._build_plan(plan_name, row, cache, bundle, index_override=index)
        out[plan_name] = {
            str(size): _forward_pool_diff(baseline.ranking[:size], plan.ranking[:size])
            for size in POOL_SIZES
        }
    return {"target_period": row.period, "plans": out}


def _forward_pool_diff(baseline_pool: Sequence[int], candidate_pool: Sequence[int]) -> dict[str, Any]:
    baseline_set = set(baseline_pool)
    candidate_set = set(candidate_pool)
    return {
        "added": sorted(candidate_set - baseline_set),
        "removed": sorted(baseline_set - candidate_set),
    }


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    best = payload["diff_attribution"]["top_positive_net"][0]
    return {
        "best_positive_net_key": best["key"],
        "best_avg_net_hits": best["avg_net_hits"],
        "best_added_hit_rate": best["added_hit_rate"],
        "best_removed_hit_rate": best["removed_hit_rate"],
        "production_allowed": False,
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage74_diff_number_attribution_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage74_diff_number_attribution_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage74 - Diff Number Attribution",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        f"- train/test: `{payload['train_periods']}` / `{payload['test_periods']}`",
        "",
        "## Top Positive Net",
        "",
    ]
    for row in payload["diff_attribution"]["top_positive_net"]:
        lines.append(_row_line(row))
    lines.extend(["", "## Top Added Hit Rate", ""])
    for row in payload["diff_attribution"]["top_added_hit_rate"][:8]:
        lines.append(_row_line(row))
    lines.extend(["", "## Forward Diff", "", f"- target_period: `{payload['forward_diff']['target_period']}`"])
    for plan, by_size in payload["forward_diff"]["plans"].items():
        size20 = by_size["20"]
        lines.append(f"- `{plan}` pool20 added `{_fmt(size20['added'])}` removed `{_fmt(size20['removed'])}`")
    return "\n".join(lines) + "\n"


def _row_line(row: Mapping[str, Any]) -> str:
    return (
        f"- `{row['key']}` changed `{row['avg_changed_count']:.3f}`, "
        f"added_hits `{row['avg_added_hits']:.3f}`, removed_hits `{row['avg_removed_hits']:.3f}`, "
        f"net `{row['avg_net_hits']:+.3f}`, added_rate `{row['added_hit_rate']:.3f}`, "
        f"removed_rate `{row['removed_hit_rate']:.3f}`"
    )


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values) if values else "-"


def _parse_args(argv: Sequence[str] | None = None) -> Stage74Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "predict" / "keno8_predict_data.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument("--live-forecast", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    return Stage74Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage74] top positive diff attribution:")
    for row in result["diff_attribution"]["top_positive_net"][:8]:
        print(f"  {row['key']}: net={row['avg_net_hits']:+.3f} added_rate={row['added_hit_rate']:.3f}")
