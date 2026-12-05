"""Markdown reporting for Stage106 neighbor router gates."""
from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    lines += summary(payload)
    lines += top_table("Top Policies", payload["top_policies"])
    lines += block_table(payload)
    lines += forward_table(payload)
    lines += verdict(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    config = payload["config"]
    return [
        "# Stage106 - Neighbor Router Gates",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval_periods: `{config['eval_periods']}`",
        f"- warmup_periods: `{config['warmup_periods']}`",
        f"- eval_range: `{payload['eval_range']}`",
        f"- extra_actual_period: `{config['extra_actual_period']}`",
        "",
    ]


def summary(payload: Mapping[str, Any]) -> list[str]:
    verdict_row = payload["verdict"]
    return [
        "## Summary",
        "",
        f"- baseline_policy: `{payload['baseline']['name']}` / `{payload['baseline']['no_top_roi']:+.2%}`",
        f"- best_policy: `{verdict_row['best_policy']}` / `{verdict_row['best_policy_no_top_roi']:+.2%}`",
        f"- lift_vs_baseline: `{verdict_row['lift_vs_baseline']:+.2%}`",
        f"- production_allowed: `{verdict_row['production_allowed']}`",
        "",
    ]


def top_table(title: str, rows: list[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| rank | policy | bet | stake | net | ROI | no-top ROI | avg arms | avg tickets | ge4 | ge5 | skipped | max DD |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows[:20], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | {row['no_top_roi']:+.2%} | "
            f"{row['avg_arms']:.2f} | {row['avg_tickets']:.2f} | {row['ge4_periods']} | "
            f"{row['ge5_periods']} | {row['skipped_periods']} | {row['max_drawdown']:.0f} |"
        )
    return lines + [""]


def block_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Block Audit",
        "",
        "| policy | block | range | stake | net | no-top ROI | skipped | ge4 | ge5 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in payload["verdict"]["block_policy_names"]:
        for row in payload["block_audit"].get(name, []):
            lines.append(
                f"| `{name}` | {row['block']} | `{row['first_period']}-{row['last_period']}` | "
                f"{row['total_stake']:.0f} | {row['total_net']:+.0f} | "
                f"{row['no_top_roi']:+.2%} | {row['skipped_periods']} | "
                f"{row['ge4_periods']} | {row['ge5_periods']} |"
            )
    return lines + [""]


def forward_table(payload: Mapping[str, Any]) -> list[str]:
    rows = payload.get("forward_policies") or {}
    if not rows:
        return []
    lines = [
        "## Forward Check",
        "",
        "| policy | selected arms | stake | net | best hits | tickets |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        arms = ", ".join(row.get("arms") or [])
        evaluation = row.get("evaluation") or {}
        lines.append(
            f"| `{name}` | `{arms}` | {evaluation.get('stake', 0):.0f} | "
            f"{evaluation.get('net', 0):+.0f} | {evaluation.get('best_hits', 0):.0f} | "
            f"{evaluation.get('ticket_count', 0):.0f} |"
        )
    return lines + [""]


def verdict(payload: Mapping[str, Any]) -> list[str]:
    row = payload["verdict"]
    lines = [
        "## Verdict",
        "",
        f"- best_policy: `{row['best_policy']}`",
        f"- recommendation: {row['recommendation']}",
    ]
    for note in row["notes"]:
        lines.append(f"- note: {note}")
    return lines + [""]
