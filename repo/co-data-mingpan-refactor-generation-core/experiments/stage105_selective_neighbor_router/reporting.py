"""Markdown reporting for Stage105 selective neighbor router."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    lines += top_table("Top Arms", payload["top_arms"])
    lines += top_table("Top Portfolios", payload["top_portfolios"])
    lines += block_table(payload)
    lines += forward_lines(payload)
    lines += verdict_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    config = payload["config"]
    return [
        "# Stage105 - Selective Neighbor Router",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval_periods: `{config['eval_periods']}`",
        f"- extra_actual_period: `{config['extra_actual_period']}`",
        "",
    ]


def top_table(title: str, rows: list[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| rank | name | bet | stake | net | ROI | no-top net | no-top ROI | avg tickets | ge4 | ge5 | max DD |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows[:15], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | "
            f"{row['total_net_no_top']:+.0f} | {row['no_top_roi']:+.2%} | "
            f"{row['avg_tickets']:.2f} | {row['ge4_periods']} | {row['ge5_periods']} | "
            f"{row['max_drawdown']:.0f} |"
        )
    return lines + [""]


def block_table(payload: Mapping[str, Any]) -> list[str]:
    names = (
        "static_data_halo3_c1",
        "static_data_halo4_c1",
        "static_data_halo5_c1",
        "static_data_halo7_c1",
        "static_data_halo8_c1",
        "static_stage103_yield",
        "hybrid_data5_c1_yield",
        "router_no_top_w60_b1",
        "router_no_top_w60_b2",
    )
    lines = [
        "## Block Audit",
        "",
        "| policy | block | range | stake | net | no-top ROI | ge4 | ge5 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        if name not in payload["block_audit"]:
            continue
        for row in payload["block_audit"][name]:
            lines.append(
                f"| `{name}` | {row['block']} | `{row['first_period']}-{row['last_period']}` | "
                f"{row['total_stake']:.0f} | {row['total_net']:+.0f} | "
                f"{row['no_top_roi']:+.2%} | {row['ge4_periods']} | {row['ge5_periods']} |"
            )
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Forward Arms", ""]
    for name, row in payload["forward_arms"].items():
        if name not in payload["arm_metrics"]:
            continue
        evaluation = row.get("evaluation") or {}
        lines.append(
            f"- `{name}` stake={evaluation.get('stake')} net={evaluation.get('net')} "
            f"best_hits={evaluation.get('best_hits')} tickets={ticket_count(row)}"
        )
    return lines + [""]


def ticket_count(row: Mapping[str, Any]) -> int:
    return sum(len(values) for values in row.get("tickets_by_play", {}).values())


def verdict_lines(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload["verdict"]
    return [
        "## Verdict",
        "",
        f"- production_allowed: `{verdict['production_allowed']}`",
        f"- best_arm: `{verdict['best_arm']}` / `{verdict['best_arm_no_top_roi']:+.2%}`",
        f"- best_portfolio: `{verdict['best_portfolio']}` / `{verdict['best_portfolio_no_top_roi']:+.2%}`",
        f"- recommendation: {verdict['recommendation']}",
        "",
    ]
