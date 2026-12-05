"""Markdown reporting for Stage88 full80 strategy policy."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header_lines(payload) + selector_table(payload) + baseline_table(payload)
    lines += hindsight_lines(payload) + forward_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header_lines(payload: Mapping[str, Any]) -> list[str]:
    return [
        "# Stage88 - Full80 Strategy Policy",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{payload['data_scope']['eval_first_period']}` to `{payload['data_scope']['eval_last_period']}`",
        f"- actions: `{payload['config']['action_count']}`",
        f"- max tickets/action: `{payload['config']['max_tickets_per_period']}`",
        "",
    ]


def selector_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Rolling Selectors",
        "",
        "| selector | bet periods | stake | net | ROI | no-large-top ROI | max DD | best share |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["selectors"].values():
        lines.append(
            f"| `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | {row['no_large_top_roi']:+.2%} | "
            f"{row['max_drawdown']:.0f} | {row['best_win_share']:.2%} |"
        )
    return lines + [""]


def baseline_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Fixed Baselines",
        "",
        "| baseline | bet periods | stake | net | ROI | no-large-top ROI | max DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in payload["fixed_baselines"].items():
        lines.append(
            f"| `{name}` | {row['bet_periods']} | {row['total_stake']:.0f} | {row['total_net']:+.0f} | "
            f"{row['roi']:+.2%} | {row['no_large_top_roi']:+.2%} | {row['max_drawdown']:.0f} |"
        )
    return lines + [""]


def hindsight_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Hindsight Fixed Best", "", "> Not promotable. This table shows max-of-N risk.", ""]
    for row in payload["hindsight_not_promotable"]["by_no_large_top_roi"][:5]:
        lines.append(
            f"- `{row['action']}` no-large-top ROI {row['no_large_top_roi']:+.2%}, "
            f"raw ROI {row['roi']:+.2%}, net {row['total_net']:+.0f}"
        )
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Forward Shadow", ""]
    for selector, row in payload["forward_shadow"]["selectors"].items():
        lines.append(
            f"- `{selector}` -> `{row['action']}` ({row['ticket_count']} tickets, stake {row['stake']:.0f})"
        )
    return lines
