"""Markdown reporting for Stage113 hybrid jackpot portfolios."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def markdown(payload: Mapping[str, Any]) -> str:
    lines = _header(payload)
    lines += _table("Recent Window", payload.get("top_recent") or ())
    lines += _table("Long Window", payload.get("top_long") or ())
    lines += _forward(payload)
    lines += _verdict(payload)
    return "\n".join(lines).rstrip() + "\n"


def _header(payload: Mapping[str, Any]) -> list[str]:
    config = payload.get("config") or {}
    return [
        "# Stage113 - Hybrid Jackpot Portfolio",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- recent_periods: `{config.get('recent_periods')}`",
        f"- long_periods: `{config.get('long_periods')}`",
        "",
        "> Shadow-only. Combines mainline jackpot exposure with independent previous-draw/cold/gap tickets.",
        "",
    ]


def _table(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| rank | plan | stake | net | no-top ROI | top periods | remove-best ROI | max DD | tickets/period |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows[:20], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['no_top_roi']:+.2%} | "
            f"{row['top_event_periods']} | {row['remove_best_roi']:+.2%} | "
            f"{row['max_drawdown']:.0f} | {row['avg_ticket_count']:.2f} |"
        )
    return lines + [""]


def _forward(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Forward Plans",
        "",
        "| plan | stake | tickets | top probability approx |",
        "|---|---:|---:|---:|",
    ]
    for name, row in (payload.get("forward") or {}).items():
        lines.append(
            f"| `{name}` | {row.get('stake', 0):.0f} | {row.get('ticket_count', 0)} | "
            f"{row.get('top_prob_approx', 0):.6%} |"
        )
    return lines + [""]


def _verdict(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload.get("verdict") or {}
    return [
        "## Verdict",
        "",
        f"- best_recent: `{verdict.get('best_recent')}`",
        f"- best_long: `{verdict.get('best_long')}`",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- recommendation: {verdict.get('recommendation')}",
        "",
    ]
