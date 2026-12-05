"""Markdown reporting for Stage107 xuan5 micro-adjustment."""
from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    lines += top_table("Top Causal Policies", payload["top_policies"])
    lines += top_table("Oracle Upper Bounds", payload["oracle_rows"])
    lines += block_table(payload)
    lines += forward_table(payload)
    lines += verdict(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    config = payload["config"]
    return [
        "# Stage107 - Xuan5 Micro Adjustment",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval_periods: `{config['eval_periods']}`",
        f"- eval_range: `{payload['eval_range']}`",
        f"- extra_actual_period: `{config['extra_actual_period']}`",
        "",
    ]


def top_table(title: str, rows: list[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| rank | name | bet | stake | net | no-top ROI | avg tickets | ge3 | ge4 | ge5 | max DD |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows[:20], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['no_top_roi']:+.2%} | "
            f"{row['avg_tickets']:.2f} | {row['ge3_periods']} | {row['ge4_periods']} | "
            f"{row['ge5_periods']} | {row['max_drawdown']:.0f} |"
        )
    return lines + [""]


def block_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Block Audit",
        "",
        "| policy | block | range | stake | net | no-top ROI | ge4 | ge5 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for name in payload["verdict"]["block_policy_names"]:
        for row in payload["block_audit"].get(name, []):
            lines.append(
                f"| `{name}` | {row['block']} | `{row['first_period']}-{row['last_period']}` | "
                f"{row['total_stake']:.0f} | {row['total_net']:+.0f} | "
                f"{row['no_top_roi']:+.2%} | {row['ge4_periods']} | {row['ge5_periods']} |"
            )
    return lines + [""]


def forward_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Forward Check",
        "",
        "| policy | tickets | stake | net | best hits |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in payload["forward"].items():
        evaluation = row.get("evaluation") or {}
        lines.append(
            f"| `{name}` | {evaluation.get('ticket_count', 0):.0f} | "
            f"{evaluation.get('stake', 0):.0f} | {evaluation.get('net', 0):+.0f} | "
            f"{evaluation.get('best_hits', 0):.0f} |"
        )
    return lines + [""]


def verdict(payload: Mapping[str, Any]) -> list[str]:
    row = payload["verdict"]
    lines = [
        "## Verdict",
        "",
        f"- best_causal_policy: `{row['best_policy']}` / `{row['best_policy_no_top_roi']:+.2%}`",
        f"- best_oracle: `{row['best_oracle']}` / `{row['best_oracle_no_top_roi']:+.2%}`",
        f"- production_allowed: `{row['production_allowed']}`",
        f"- recommendation: {row['recommendation']}",
    ]
    for note in row["notes"]:
        lines.append(f"- note: {note}")
    return lines + [""]
