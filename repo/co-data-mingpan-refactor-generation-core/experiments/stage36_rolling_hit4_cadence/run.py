"""Stage36 v4: rolling hit4+ cadence confidence indicator.

This matches the design proposed in `pro推荐方向.md` (May-18 revision):

    Y_t              = 1[hits_t >= 4]
    rolling5_C_t     = 1[max(Y_{t-4}, ..., Y_t) = 1]              (overlap)
    block5_B_j       = 1[max(Y_{5j}, ..., Y_{5j+4}) = 1]          (no overlap)
    block5_wilson    = Wilson(LB95)(block5_B_j)                    (confidence)
    longest_drought  = longest run of Y_t = 0
    last60 / last120 / last240 no-hit5 ROI                         (downstream)

The xuan5 chance baseline is `P(hit4+) ~= 0.01273`, so
`P(5-period block has >=1 hit4+) = 1 - (1 - 0.01273)^5 ~= 0.062`.
A cadence winner must beat that floor with statistical headroom.

Promotion gate (conservative v1, per pro):

    block5_wilson_lower >= 0.20
    block5_wilson_lower >= top3_fill2.block5_wilson_lower + 0.05
    last60_no_hit5_ROI  >= -0.10
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.roi import BASE_STAKE

DEFAULT_POLICY_ROWS = (
    ROOT
    / "reports"
    / "experiments"
    / "v34_adaptive_policy_sweep_20260517"
    / "stage24_xuan5_policy_rows.json"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "reports"
    / "experiments"
    / "v53_rolling_hit4_cadence_20260519"
)
LAST_WINDOWS = (60, 120, 240)
WILSON_Z_95 = 1.959963984540054
RANDOM_TICKET_HIT4PLUS_RATE = 0.01273
RANDOM_BLOCK5_RATE = 1.0 - (1.0 - RANDOM_TICKET_HIT4PLUS_RATE) ** 5
DEFAULT_MAIN_POLICY = "top3_fill2"
DEFAULT_EXPLORATION_POLICY = "raw_top5"
PROMOTION_BLOCK5_FLOOR = 0.20
PROMOTION_BLOCK5_MARGIN_OVER_MAIN = 0.05
PROMOTION_LAST60_ROI_FLOOR = -0.10


@dataclass(frozen=True)
class Stage36CadenceConfig:
    policy_rows: Path
    output_dir: Path
    main_policy: str
    exploration_policy: str


def run(config: Stage36CadenceConfig) -> dict[str, Any]:
    rows = load_rows(config.policy_rows)
    by_policy = group_by_policy(rows)
    metrics_by_policy = {policy: cadence_metrics(events) for policy, events in by_policy.items()}
    ranking = ranked_by_block5_wilson(metrics_by_policy)
    recommendation = build_recommendation(metrics_by_policy, ranking, config)
    payload = {
        "stage": "stage36_rolling_hit4_cadence",
        "config": report_config(config),
        "random_baseline": {
            "single_period_hit4plus_rate": RANDOM_TICKET_HIT4PLUS_RATE,
            "block5_at_least_one_rate": round(RANDOM_BLOCK5_RATE, 6),
        },
        "policy_count": len(by_policy),
        "period_count_per_policy": {p: len(events) for p, events in by_policy.items()},
        "ranking": [entry_with_policy(policy, metrics_by_policy[policy]) for policy in ranking],
        "recommendation": recommendation,
    }
    write_outputs(payload, config.output_dir)
    return payload


def load_rows(path: Path) -> list[dict[str, Any]]:
    data = read_json(path)
    if not isinstance(data, list):
        raise TypeError(f"expected list at {path}")
    return data


def group_by_policy(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_policy: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        period = str(row["period"])
        policy = str(row["policy"])
        by_policy.setdefault(policy, []).append(
            {
                "period": period,
                "hits": int(row["hits"]),
                "stake": float(row.get("stake", BASE_STAKE)),
                "gross_prize": float(row.get("gross_prize", 0.0)),
                "net_profit": float(row.get("net_profit", 0.0)),
                "Y": 1 if int(row["hits"]) >= 4 else 0,
                "is_hit5": int(row["hits"]) == 5,
            }
        )
    for policy in by_policy:
        by_policy[policy].sort(key=lambda event: int(event["period"]))
    return by_policy


def cadence_metrics(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    y_series = [int(event["Y"]) for event in events]
    metrics = {
        "period_count": len(events),
        "single_period_hit4plus_rate": rate(y_series),
        "hit4plus_count": sum(y_series),
        "longest_hit4plus_drought": longest_zero_run(y_series),
        "rolling5_success_rate": rolling5_rate(y_series),
        "block5": block5_metrics(y_series),
    }
    for window in LAST_WINDOWS:
        scoped = events[-int(window):]
        scoped_y = [int(event["Y"]) for event in scoped]
        metrics[f"last{window}"] = {
            "period_count": len(scoped),
            "single_period_hit4plus_rate": rate(scoped_y),
            "hit4plus_count": sum(scoped_y),
            "longest_hit4plus_drought": longest_zero_run(scoped_y),
            "rolling5_success_rate": rolling5_rate(scoped_y),
            "block5": block5_metrics(scoped_y),
            "roi_without_hit5": roi_without_hit5(scoped),
            "max_drawdown": max_drawdown(scoped),
        }
    return metrics


def rate(values: Sequence[int]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    return round(sum(values) / n, 6)


def longest_zero_run(values: Sequence[int]) -> int:
    longest = 0
    current = 0
    for value in values:
        if int(value) == 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def rolling5_rate(values: Sequence[int]) -> float:
    if len(values) < 5:
        return 0.0
    flags = [1 if max(values[i - 4 : i + 1]) == 1 else 0 for i in range(4, len(values))]
    if not flags:
        return 0.0
    return round(sum(flags) / len(flags), 6)


def block5_metrics(values: Sequence[int]) -> dict[str, Any]:
    n = len(values)
    block_count = n // 5
    if block_count == 0:
        return {
            "block_count": 0,
            "success_count": 0,
            "rate": 0.0,
            "wilson_lower_95": 0.0,
            "wilson_upper_95": 0.0,
        }
    successes = sum(1 for j in range(block_count) if max(values[5 * j : 5 * j + 5]) == 1)
    lower, upper = wilson_interval(successes, block_count)
    return {
        "block_count": int(block_count),
        "success_count": int(successes),
        "rate": round(successes / block_count, 6),
        "wilson_lower_95": round(lower, 6),
        "wilson_upper_95": round(upper, 6),
    }


def wilson_interval(k: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def roi_without_hit5(events: Sequence[Mapping[str, Any]]) -> float:
    total_stake = sum(float(event["stake"]) for event in events)
    if total_stake <= 0.0:
        return 0.0
    gross_no5 = sum(
        float(event["gross_prize"]) if not event["is_hit5"] else 0.0 for event in events
    )
    return round((gross_no5 - total_stake) / total_stake, 6)


def max_drawdown(events: Sequence[Mapping[str, Any]]) -> float:
    cumulative = 0.0
    peak = 0.0
    max_dd = 0.0
    for event in events:
        cumulative += float(event["net_profit"])
        if cumulative > peak:
            peak = cumulative
        max_dd = max(max_dd, peak - cumulative)
    return round(max_dd, 4)


def ranked_by_block5_wilson(metrics_by_policy: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return sorted(
        metrics_by_policy,
        key=lambda policy: (
            float(metrics_by_policy[policy]["block5"]["wilson_lower_95"]),
            float(metrics_by_policy[policy]["block5"]["rate"]),
            -int(metrics_by_policy[policy]["longest_hit4plus_drought"]),
        ),
        reverse=True,
    )


def entry_with_policy(policy: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {"policy": policy, **metrics}


def build_recommendation(
    metrics_by_policy: Mapping[str, Mapping[str, Any]],
    ranking: Sequence[str],
    config: Stage36CadenceConfig,
) -> dict[str, Any]:
    main = config.main_policy
    if main not in metrics_by_policy:
        raise ValueError(f"main_policy {main} not found in policy rows")
    main_block5 = metrics_by_policy[main]["block5"]
    main_block5_wilson = float(main_block5["wilson_lower_95"])
    leader_policy = ranking[0]
    leader_metrics = metrics_by_policy[leader_policy]
    leader_block5_wilson = float(leader_metrics["block5"]["wilson_lower_95"])
    leader_last60 = leader_metrics["last60"]
    leader_passes_gate = (
        leader_block5_wilson >= PROMOTION_BLOCK5_FLOOR
        and leader_block5_wilson >= main_block5_wilson + PROMOTION_BLOCK5_MARGIN_OVER_MAIN
        and float(leader_last60["roi_without_hit5"]) >= PROMOTION_LAST60_ROI_FLOOR
    )
    selected = leader_policy if leader_passes_gate and leader_policy != main else main
    return {
        "main_policy": main,
        "exploration_policy": config.exploration_policy,
        "leader_policy": leader_policy,
        "main_block5_wilson_lower": main_block5_wilson,
        "leader_block5_wilson_lower": leader_block5_wilson,
        "leader_passes_gate": bool(leader_passes_gate),
        "selected_policy": selected,
        "gate": {
            "block5_wilson_floor": PROMOTION_BLOCK5_FLOOR,
            "block5_wilson_margin_over_main": PROMOTION_BLOCK5_MARGIN_OVER_MAIN,
            "last60_roi_no5_floor": PROMOTION_LAST60_ROI_FLOOR,
        },
    }


def report_config(config: Stage36CadenceConfig) -> dict[str, Any]:
    return {
        "policy_rows": str(config.policy_rows),
        "output_dir": str(config.output_dir),
        "main_policy": config.main_policy,
        "exploration_policy": config.exploration_policy,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage36_rolling_hit4_cadence_report.json", dict(payload))
    (output_dir / "stage36_rolling_hit4_cadence_summary.md").write_text(
        markdown_report(payload), encoding="utf-8"
    )


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage36 rolling hit4+ cadence", ""]
    rb = payload["random_baseline"]
    lines.append(f"random_single_period_hit4plus_rate: `{rb['single_period_hit4plus_rate']}`")
    lines.append(f"random_block5_at_least_one_rate: `{rb['block5_at_least_one_rate']}`")
    lines.append(f"policy_count: `{payload['policy_count']}`")
    lines.extend(["", "## Cadence ranking (block5 Wilson lower)", ""])
    lines.append(
        "| rank | policy | n | hit4+ | hit4+ rate | block5 rate | "
        "block5 Wilson LB | longest drought | rolling5 rate |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for index, entry in enumerate(payload["ranking"], start=1):
        b5 = entry["block5"]
        lines.append(
            f"| {index} | {entry['policy']} | {entry['period_count']} | "
            f"{entry['hit4plus_count']} | {entry['single_period_hit4plus_rate']} | "
            f"{b5['rate']} | {b5['wilson_lower_95']} | "
            f"{entry['longest_hit4plus_drought']} | {entry['rolling5_success_rate']} |"
        )
    lines.extend(["", "## last60 detail per policy", ""])
    lines.append(
        "| policy | n | hit4+ | hit4+ rate | block5 rate | block5 Wilson LB | "
        "longest drought | ROI no5 | DD |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for entry in payload["ranking"]:
        last60 = entry["last60"]
        b5 = last60["block5"]
        lines.append(
            f"| {entry['policy']} | {last60['period_count']} | {last60['hit4plus_count']} | "
            f"{last60['single_period_hit4plus_rate']} | {b5['rate']} | "
            f"{b5['wilson_lower_95']} | {last60['longest_hit4plus_drought']} | "
            f"{last60['roi_without_hit5']} | {last60['max_drawdown']} |"
        )
    recommendation = payload["recommendation"]
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"- main_policy: `{recommendation['main_policy']}`",
            f"- exploration_policy: `{recommendation['exploration_policy']}`",
            f"- leader_policy: `{recommendation['leader_policy']}`",
            f"- main_block5_wilson_lower: `{recommendation['main_block5_wilson_lower']}`",
            f"- leader_block5_wilson_lower: `{recommendation['leader_block5_wilson_lower']}`",
            f"- leader_passes_gate: `{recommendation['leader_passes_gate']}`",
            f"- selected_policy: `{recommendation['selected_policy']}`",
            f"- gate: `{recommendation['gate']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> Stage36CadenceConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-rows", type=Path, default=DEFAULT_POLICY_ROWS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--main-policy", default=DEFAULT_MAIN_POLICY)
    parser.add_argument("--exploration-policy", default=DEFAULT_EXPLORATION_POLICY)
    args = parser.parse_args(argv)
    return Stage36CadenceConfig(
        policy_rows=args.policy_rows,
        output_dir=args.output_dir,
        main_policy=args.main_policy,
        exploration_policy=args.exploration_policy,
    )


def main(argv: list[str] | None = None) -> int:
    payload = run(parse_args(argv))
    summary = {
        "recommendation": payload["recommendation"],
        "top3_leaderboard": payload["ranking"][:3],
        "random_baseline": payload["random_baseline"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
