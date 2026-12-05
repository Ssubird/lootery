"""Markdown reporting for Stage92 parity Monte Carlo augmentation."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header_lines(payload) + selector_lines(payload) + comparison_lines(payload)
    lines += forward_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header_lines(payload: Mapping[str, Any]) -> list[str]:
    config = payload["config"]
    scope = payload["data_scope"]
    return [
        "# Stage92 - Parity Monte Carlo Augmentation",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{scope['eval_first_period']}` to `{scope['eval_last_period']}`",
        f"- actions: `{config['action_count']}`, feature_dim: `{config['feature_dim']}`",
        f"- augmentation_factor: `{config['augmentation_factor']}`",
        "",
    ]


def selector_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Augmented Deep Selectors",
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
    lines = ["## Strategy Comparisons", ""]
    for name, row in payload["comparisons"].items():
        lines.append(
            f"- `{name}` ROI {row['roi']:+.2%}, no-large-top {row['no_large_top_roi']:+.2%}, "
            f"net {row['total_net']:+.0f}"
        )
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Forward Shadow", ""]
    for name, row in payload["forward_shadow"]["selectors"].items():
        lines.append(f"- `{name}` -> `{row['action']}` ({row['ticket_count']} tickets, stake {row['stake']:.0f})")
    return lines
