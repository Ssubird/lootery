"""Markdown reporting for Stage102 DBSCAN reverse-pool gate audit."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

BASELINE_POOLS = (
    "yield_ticket_pool",
    "jackpot_ticket_pool",
    "dual_ticket_union",
    "yield_fill15",
    "jackpot_fill15",
    "dual_fill15",
    "dual_fill20",
)


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header_lines(payload)
    lines += negative_lines(payload)
    lines += top_delta_lines(payload)
    lines += focus_metric_lines(payload)
    lines += block_lines(payload)
    lines += forward_lines(payload)
    lines += verdict_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header_lines(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["scope"]
    return [
        "# Stage102 - DBSCAN Reverse Pool Gate",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- overlap: `{scope['overlap_periods']}` (`{scope['overlap_first_period']}` - `{scope['overlap_last_period']}`)",
        f"- stage72_test_overlap: `{scope['stage72_test_overlap_periods']}` (`{scope['stage72_test_first_period']}` - `{scope['stage72_test_last_period']}`)",
        f"- negative_key: `{payload['config']['negative_key']}`",
        "",
    ]


def negative_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Negative Pool Audit", ""]
    for name, row in payload["negative_pool_audit"].items():
        lines.append(
            f"- `{name}` avg `{row['avg_hits']:.3f}` vs random `{row['random_expected_hits']:.3f}`, "
            f"delta `{row['delta_vs_random']:+.3f}`, zero `{row['zero_hit_count']}`"
        )
    return lines + [""]


def top_delta_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Top Gate Deltas",
        "",
        "| scope | variant | baseline | active | avg hits | delta | lift | ge5 delta | ci95 | p(mean<=0) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope, rows in payload["top_deltas"].items():
        lines += top_delta_scope_lines(scope, rows)
    return lines + [""]


def top_delta_scope_lines(scope: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    out = []
    for row in rows[:8]:
        ci_low, ci_high = row["bootstrap_ci95"]
        out.append(
            f"| `{scope}` | `{row['name']}` | `{row['baseline_pool']}` | {row['active_periods']} | "
            f"{row['avg_hits_active']:.3f} | {row['avg_hit_delta_vs_baseline']:+.3f} | "
            f"{row['hit_lift']:+.3f} | {row['ge5_delta_vs_baseline']:+d} | "
            f"`[{ci_low:+.3f}, {ci_high:+.3f}]` | {row['p_mean_le_zero']:.3f} |"
        )
    return out


def focus_metric_lines(payload: Mapping[str, Any]) -> list[str]:
    metrics = payload["pool_metrics"]["stage72_test_overlap"]
    names = ("yield_fill15", "jackpot_fill15", "dual_fill15", "dual_fill20")
    lines = [
        "## Holdout Baselines",
        "",
        "| pool | active | avg size | avg hits | random exp | lift | ge5 | ge6 | ge7 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        row = metrics[name]
        lines.append(
            f"| `{name}` | {row['active_periods']} | {row['avg_pool_size']:.2f} | {row['avg_hits_active']:.3f} | "
            f"{row['random_expected_hits']:.3f} | {row['hit_lift']:+.3f} | {row['ge5_active']} | "
            f"{row['ge6_active']} | {row['ge7_active']} |"
        )
    return lines + [""]


def block_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Holdout Block Audit",
        "",
        "| pool | block | period range | active | avg hits | lift | ge5 | ge6 | ge7 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rows in payload["block_audit"].items():
        lines += block_pool_lines(name, rows)
    return lines + [""]


def block_pool_lines(name: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    out = []
    for row in rows:
        out.append(
            f"| `{name}` | {row['block']} | `{row['first_period']}-{row['last_period']}` | "
            f"{row['active_periods']} | {row['avg_hits_active']:.3f} | {row['hit_lift']:+.3f} | "
            f"{row['ge5_active']} | {row['ge6_active']} | {row['ge7_active']} |"
        )
    return out


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    forward = payload["forward_pools"]
    lines = ["## Forward Shadow", "", f"- target_period: `{forward['target_period']}`"]
    lines.append(f"- dbscan_negative_pool: `{fmt(forward['negative_pool'])}`")
    for name, row in forward["pools"].items():
        if name in BASELINE_POOLS or name.endswith("hard_refill6"):
            lines.append(f"- `{name}` size={row['size']}: `{fmt(row['numbers'])}`")
    return lines + [""]


def verdict_lines(payload: Mapping[str, Any]) -> list[str]:
    verdict_row = payload["verdict"]
    return [
        "## Verdict",
        "",
        f"- production_allowed: `{verdict_row['production_allowed']}`",
        f"- best_stage72_test_variant: `{verdict_row['best_stage72_test_variant']}`",
        f"- best_delta_vs_baseline: `{verdict_row['best_delta_vs_baseline']:+.3f}`",
        f"- bootstrap_ci95_low: `{verdict_row['bootstrap_ci95_low']:+.3f}`",
        f"- dbscan_gate_helped_holdout: `{verdict_row['dbscan_gate_helped_holdout']}`",
        f"- recommendation: {verdict_row['recommendation']}",
        "",
    ]


def fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in values)
