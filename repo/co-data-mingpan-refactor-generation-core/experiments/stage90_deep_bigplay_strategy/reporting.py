"""Markdown reporting for Stage90 deep big-play strategy."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header_lines(payload) + selector_lines(payload)
    lines += baseline_lines(payload) + hindsight_lines(payload) + forward_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header_lines(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    config = payload["config"]
    return [
        "# Stage90 - Deep Big-Play Strategy",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{scope['eval_first_period']}` to `{scope['eval_last_period']}`",
        f"- actions: `{config['action_count']}`, feature_dim: `{config['feature_dim']}`",
        f"- plays: `{', '.join(config['plays'])}`",
        "",
    ]


def selector_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Selectors",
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


def baseline_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Baselines", ""]
    for name, row in payload["baselines"].items():
        lines.append(
            f"- `{name}` ROI {row['roi']:+.2%}, no-large-top {row['no_large_top_roi']:+.2%}, "
            f"net {row['total_net']:+.0f}"
        )
    return lines + [""]


def hindsight_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Hindsight Fixed Best", "", "> Not promotable. This table shows max-of-N risk.", ""]
    for row in payload["hindsight_not_promotable"]["by_roi"][:5]:
        lines.append(
            f"- `{row['action']}` ROI {row['roi']:+.2%}, no-large-top "
            f"{row['no_large_top_roi']:+.2%}, net {row['total_net']:+.0f}"
        )
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Forward Shadow", ""]
    for name, row in payload["forward_shadow"]["selectors"].items():
        lines.append(f"- `{name}` -> `{row['action']}` ({row['ticket_count']} tickets, stake {row['stake']:.0f})")
    return lines
