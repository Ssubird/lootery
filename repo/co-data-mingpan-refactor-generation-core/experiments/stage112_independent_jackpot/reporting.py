"""Markdown reporting for Stage112 independent jackpot audit."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def markdown(payload: Mapping[str, Any]) -> str:
    lines = _header(payload)
    lines += _legacy(payload)
    lines += _table("Recent Window", payload.get("top_recent") or ())
    lines += _table("Long Window", payload.get("top_long") or ())
    lines += _forward(payload)
    lines += _verdict(payload)
    return "\n".join(lines).rstrip() + "\n"


def _header(payload: Mapping[str, Any]) -> list[str]:
    config = payload.get("config") or {}
    return [
        "# Stage112 - Independent Jackpot Audit",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- recent_periods: `{config.get('recent_periods')}`",
        f"- long_periods: `{config.get('long_periods')}`",
        "",
        "> Shadow-only. Uses only previous draws/cold/gap rankings, not mainline ranking sources.",
        "",
    ]


def _legacy(payload: Mapping[str, Any]) -> list[str]:
    legacy = payload.get("legacy_stage100") or {}
    best = legacy.get("best_rule") or {}
    return [
        "## Legacy Stage100 Jackpot Model",
        "",
        f"- report: `{legacy.get('report_path') or 'missing'}`",
        f"- best_rule: `{best.get('play') or 'n/a'}::{best.get('name') or 'n/a'}`",
        f"- net: `{best.get('total_net')}`",
        f"- no_large_top_roi: `{best.get('no_large_top_roi')}`",
        f"- exact_top_events: `{best.get('exact_top_events')}`",
        "",
    ]


def _table(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| rank | plan | periods | stake | net | no-top ROI | exact top | remove-best ROI | best share | max DD |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows[:20], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | {row['periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['no_top_roi']:+.2%} | {row['exact_top_periods']} | "
            f"{row['remove_best_roi']:+.2%} | {row['best_win_share']:.2%} | {row['max_drawdown']:.0f} |"
        )
    return lines + [""]


def _forward(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Forward Tickets",
        "",
        "| plan | play | tickets | stake | top probability approx |",
        "|---|---|---:|---:|---:|",
    ]
    for name, row in (payload.get("forward") or {}).items():
        lines.append(
            f"| `{name}` | `{row.get('play')}` | {row.get('ticket_count', 0)} | "
            f"{row.get('stake', 0):.0f} | {row.get('top_prob_approx', 0):.6%} |"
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
