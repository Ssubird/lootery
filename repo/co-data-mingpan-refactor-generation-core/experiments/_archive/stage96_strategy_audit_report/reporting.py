"""Markdown reporting for Stage96 strategy audit."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header_lines(payload) + summary_lines(payload) + forward_lines(payload)
    lines += period_table(payload["period_audit"][:30])
    return "\n".join(lines).rstrip() + "\n"


def header_lines(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    return [
        "# Stage96 - Strategy Audit Report",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- strategy: `{payload['strategy']['name']}`",
        f"- eval: `{scope['eval_first_period']}` to `{scope['eval_last_period']}`",
        f"- periods: `{scope['eval_periods']}`",
        "",
    ]


def summary_lines(payload: Mapping[str, Any]) -> list[str]:
    row = payload["summary"]
    return [
        "## Summary",
        "",
        f"- bet_periods: `{row['bet_periods']}`",
        f"- stake: `{row['total_stake']:.0f}`",
        f"- net: `{row['total_net']:+.0f}`",
        f"- ROI: `{row['roi']:+.2%}`",
        f"- no-large-top ROI: `{row['no_large_top_roi']:+.2%}`",
        f"- max_drawdown: `{row['max_drawdown']:.0f}`",
        f"- positive_periods: `{row['positive_periods']}`",
        "",
    ]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    row = payload["forward_shadow"]
    return [
        "## Forward Shadow",
        "",
        f"- target: `{row['target']['period']}` / `{row['target']['date']}`",
        f"- action: `{row['action']}`",
        f"- stake: `{row['stake']:.0f}`",
        f"- tickets: `{format_tickets(row['tickets'])}`",
        "",
    ]


def period_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "## Period Audit Preview",
        "",
        "| period | action | stake | gross | net | best hits | actual | tickets |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['period']}` | `{row['action']}` | {row['stake']:.0f} | {row['gross']:.0f} | "
            f"{row['net']:+.0f} | {row['best_hits']} | `{format_numbers(row['actual_numbers'])}` | "
            f"`{format_tickets(row['tickets'])}` |"
        )
    return lines + [""]


def format_tickets(tickets: Sequence[Sequence[int]]) -> str:
    if not tickets:
        return "NO_BUY"
    return " ; ".join(format_numbers(ticket) for ticket in tickets)


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)
