"""Markdown reporting for Stage108 xuan5 budget distance portfolios."""
from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    lines += theory(payload)
    lines += top_table(payload["top_recent"], "Recent Window")
    lines += top_table(payload["top_long"], "Long Window")
    lines += block_table(payload)
    lines += forward_table(payload)
    lines += verdict(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    config = payload["config"]
    return [
        "# Stage108 - Xuan5 Budget Distance Portfolios",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- recent_periods: `{config['recent_periods']}`",
        f"- long_periods: `{config['long_periods']}`",
        f"- extra_actual_period: `{config['extra_actual_period']}`",
        "",
    ]


def theory(payload: Mapping[str, Any]) -> list[str]:
    random = payload["random_baseline"]
    return [
        "## Random Baseline",
        "",
        f"- single_xuan5_hit5_prob: `{random['single_xuan5_hit5_prob']:.6f}`",
        f"- five_ticket_hit5_prob_approx: `{random['five_ticket_hit5_prob_approx']:.6f}`",
        f"- five_ticket_expected_gap_days: `{random['five_ticket_expected_gap_days']:.1f}`",
        f"- one_ticket_5x_expected_gap_days: `{random['one_ticket_5x_expected_gap_days']:.1f}`",
        "",
    ]


def top_table(rows: list[Mapping[str, Any]], title: str) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| rank | strategy | periods | stake | net | ROI | hit5 | hit5 rate | max gap | avg tickets | 90d breakeven |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows[:20], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | {row['periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | {row['hit5_periods']} | "
            f"{row['hit5_rate']:.2%} | {row['max_hit5_gap']} | {row['avg_tickets']:.2f} | "
            f"{row['breakeven_90_windows']} |"
        )
    return lines + [""]


def block_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Block Audit",
        "",
        "| strategy | block | range | stake | net | ROI | hit5 | max gap |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name in payload["verdict"]["block_policy_names"]:
        for row in payload["block_audit"].get(name, []):
            lines.append(
                f"| `{name}` | {row['block']} | `{row['first_period']}-{row['last_period']}` | "
                f"{row['total_stake']:.0f} | {row['total_net']:+.0f} | "
                f"{row['roi']:+.2%} | {row['hit5_periods']} | {row['max_hit5_gap']} |"
            )
    return lines + [""]


def forward_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Forward Check",
        "",
        "| strategy | tickets | stake | net | best hits |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in payload.get("forward", {}).items():
        evaluation = row.get("evaluation") or {}
        lines.append(
            f"| `{name}` | {evaluation.get('ticket_count', 0):.0f} | "
            f"{evaluation.get('stake', 0):.0f} | {evaluation.get('net', 0):+.0f} | "
            f"{evaluation.get('best_hits', 0):.0f} |"
        )
    return lines + [""]


def verdict(payload: Mapping[str, Any]) -> list[str]:
    row = payload["verdict"]
    return [
        "## Verdict",
        "",
        f"- best_recent: `{row['best_recent']}` / `{row['best_recent_hit5_periods']}` hit5",
        f"- best_long: `{row['best_long']}` / `{row['best_long_hit5_periods']}` hit5",
        f"- production_allowed: `{row['production_allowed']}`",
        f"- recommendation: {row['recommendation']}",
        "",
    ]
