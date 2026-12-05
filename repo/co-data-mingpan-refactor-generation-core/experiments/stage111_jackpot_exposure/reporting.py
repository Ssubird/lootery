"""Markdown reporting for Stage111 jackpot exposure planner."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def markdown(payload: Mapping[str, Any]) -> str:
    lines = _header(payload)
    lines += _baseline(payload)
    lines += _table("Recent Window", payload.get("top_recent") or ())
    lines += _table("Long Window", payload.get("top_long") or ())
    lines += _forward(payload)
    lines += _verdict(payload)
    return "\n".join(lines).rstrip() + "\n"


def _header(payload: Mapping[str, Any]) -> list[str]:
    config = payload.get("config") or {}
    return [
        "# Stage111 - Jackpot Exposure Planner",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- recent_periods: `{config.get('recent_periods')}`",
        f"- long_periods: `{config.get('long_periods')}`",
        f"- extra_actual_period: `{config.get('extra_actual_period')}`",
        "",
        "> Shadow-only. This is not a positive-EV model; it audits fixed-budget tail exposure.",
        "",
    ]


def _baseline(payload: Mapping[str, Any]) -> list[str]:
    rows = payload.get("random_baseline") or []
    lines = [
        "## Random Top-Tier Baseline",
        "",
        "| play | tickets | top probability | expected gap periods | stake |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['play']}` | {row['tickets']} | {row['top_prob']:.6%} | "
            f"{row['expected_gap']:.1f} | {row['stake']:.0f} |"
        )
    return lines + [""]


def _table(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| rank | plan | periods | stake | net | no-top ROI | top events | breakeven | remove-best ROI | avg overlap |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows[:20], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | {row['periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['no_top_roi']:+.2%} | {row['top_event_periods']} | "
            f"{row['breakeven_periods']} | {row['remove_best_roi']:+.2%} | "
            f"{row['avg_xuan5_overlap']:.2f} |"
        )
    return lines + [""]


def _forward(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Forward Plans",
        "",
        "| plan | stake | legs | tickets | top probability approx |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in (payload.get("forward") or {}).items():
        lines.append(
            f"| `{name}` | {row.get('stake', 0):.0f} | {row.get('leg_count', 0)} | "
            f"{row.get('ticket_count', 0)} | {row.get('top_prob_approx', 0):.6%} |"
        )
    return lines + [""]


def _verdict(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload.get("verdict") or {}
    return [
        "## Verdict",
        "",
        f"- best_exposure_recent: `{verdict.get('best_exposure_recent')}`",
        f"- lowest_overlap_recent: `{verdict.get('lowest_overlap_recent')}`",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- recommendation: {verdict.get('recommendation')}",
        "",
    ]
