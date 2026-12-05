"""Markdown reporting for Stage97 large-prize shadow audit."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload) + selector_table(payload) + tail_space(payload)
    lines += forward_lines(payload) + architecture_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    return [
        "# Stage97 - Large-Prize Shadow Audit",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{scope['eval_first_period']}` to `{scope['eval_last_period']}`",
        f"- action_periods: `{payload['tail_space']['action_periods']}`",
        "",
    ]


def selector_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Selector Comparison",
        "",
        "| selector | bet periods | stake | net | ROI | high-tier events | large-top events |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in payload["selectors"].items():
        tail = payload["selector_tail_metrics"][name]
        lines.append(
            f"| `{name}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | "
            f"{tail['high_tier_events']} | {tail['large_top_events']} |"
        )
    return lines + [""]


def tail_space(payload: Mapping[str, Any]) -> list[str]:
    space = payload["tail_space"]
    lines = [
        "## Tail Space",
        "",
        f"- high_tier_events: `{space['high_tier_events']}`",
        f"- large_top_events: `{space['large_top_events']}`",
        f"- large_top_surplus: `{space['large_top_surplus']:.0f}`",
        "",
    ]
    for play, row in space["by_play"].items():
        lines.append(f"- `{play}` high={row['high_tier_events']}, large_top={row['large_top_events']}")
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Forward Shadow", ""]
    for name, row in payload["forward_shadow"]["selectors"].items():
        lines.append(f"- `{name}` -> `{row['action']}` ({row['ticket_count']} tickets, stake {row['stake']:.0f})")
    return lines + [""]


def architecture_lines(payload: Mapping[str, Any]) -> list[str]:
    arch = payload["recommended_architecture"]
    return [
        "## Architecture",
        "",
        f"- primary: {arch['primary']}",
        f"- jackpot: {arch['jackpot']}",
        f"- search: {arch['search']}",
        f"- verdict: {payload['verdict']['recommendation']}",
        "",
    ]
