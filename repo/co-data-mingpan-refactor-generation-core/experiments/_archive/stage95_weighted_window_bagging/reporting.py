"""Markdown reporting for Stage95 weighted window bagging."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header_lines(payload) + selector_lines(payload) + comparison_lines(payload)
    lines += null_lines(payload) + forward_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header_lines(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    config = payload["config"]
    return [
        "# Stage95 - Weighted Window Bagging",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{scope['eval_first_period']}` to `{scope['eval_last_period']}`",
        f"- windows: `{', '.join(map(str, config['windows']))}`",
        f"- window_weights: `{', '.join(f'{value:.3f}' for value in config['window_weights'])}`",
        "",
    ]


def selector_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Weighted Selectors",
        "",
        "| selector | bet periods | stake | net | ROI | no-large-top ROI | max DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["selectors"].values():
        lines.append(
            f"| `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | "
            f"{row['no_large_top_roi']:+.2%} | {row['max_drawdown']:.0f} |"
        )
    return lines + [""]


def comparison_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Comparisons", ""]
    for name, row in payload["comparisons"].items():
        lines.append(f"- `{name}` ROI {row['roi']:+.2%}, no-large-top {row['no_large_top_roi']:+.2%}, net {row['total_net']:+.0f}")
    return lines + [""]


def null_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Random Null", ""]
    for name, row in payload["random_null"].items():
        lines.append(
            f"- `{name}` p_random_no_top_ge={row['p_random_no_top_ge_selector']:.4f}, "
            f"p_random_net_ge={row['p_random_net_ge_selector']:.4f}"
        )
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Forward Shadow", ""]
    for name, row in payload["forward_shadow"]["selectors"].items():
        lines.append(f"- `{name}` -> `{row['action']}` ({row['ticket_count']} tickets, stake {row['stake']:.0f})")
    return lines
