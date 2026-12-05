"""Markdown reporting for Stage99 expanded-play search audit."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    lines += inventory_table(payload)
    lines += play_selector_table(payload)
    lines += portfolio_table(payload)
    lines += xuan5_raw_table(payload)
    lines += block_table(payload)
    lines += forward_lines(payload)
    lines += verdict_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    return [
        "# Stage99 - Expanded Play Search",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{scope['eval_first_period']}` to `{scope['eval_last_period']}`",
        f"- actions: `{payload['config']['action_count']}`",
        f"- plays: `{', '.join(payload['config']['plays'])}`",
        f"- rule: `{payload['config']['rule']['name']}`",
        "",
    ]


def inventory_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Action Inventory",
        "",
        "| play | actions | source count | modes | avg stake |",
        "|---|---:|---:|---|---:|",
    ]
    for play, row in payload["action_inventory"].items():
        modes = ", ".join(f"{key}:{value}" for key, value in row["modes"].items())
        lines.append(f"| `{play}` | {row['actions']} | {row['sources']} | {modes} | {row['avg_stake']:.2f} |")
    return lines + [""]


def play_selector_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Per-Play Walk-Forward",
        "",
        "| play | bet periods | stake | net | ROI | no-large-top ROI | max DD | top action |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for play, row in payload["per_play_selectors"].items():
        top = row["selected_top"][0]["action"] if row["selected_top"] else "NO_BUY"
        lines.append(
            f"| `{play}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | "
            f"{row['no_large_top_roi']:+.2%} | {row['max_drawdown']:.0f} | `{top}` |"
        )
    return lines + [""]


def portfolio_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Portfolio / Router",
        "",
        "| selector | bet periods | stake | net | ROI | no-large-top ROI | max DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["portfolios"].values():
        lines.append(
            f"| `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | "
            f"{row['no_large_top_roi']:+.2%} | {row['max_drawdown']:.0f} |"
        )
    return lines + [""]


def xuan5_raw_table(payload: Mapping[str, Any]) -> list[str]:
    shadow = payload["xuan5_raw_shadow"]
    lines = [
        "## Xuan5 Raw Shadow",
        "",
        "| rule | bet periods | stake | net | ROI | no-large-top ROI | max DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in shadow["top_rules"]:
        lines.append(
            f"| `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | "
            f"{row['no_large_top_roi']:+.2%} | {row['max_drawdown']:.0f} |"
        )
    forward = shadow["forward"]
    lines += [
        "",
        f"- best_forward: `{forward['action']}` ({forward['ticket_count']} tickets, stake {forward['stake']:.0f})",
        "",
    ]
    return lines


def block_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Block Audit",
        "",
        "| selector | block | period range | stake | net | ROI | max DD |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for name, rows in payload["block_audit"].items():
        for row in rows:
            lines.append(
                f"| `{name}` | {row['block']} | `{row['first_period']}-{row['last_period']}` | "
                f"{row['total_stake']:.0f} | {row['total_net']:+.0f} | "
                f"{row['roi']:+.2%} | {row['max_drawdown']:.0f} |"
            )
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Forward Shadow", ""]
    for name, row in payload["forward_shadow"]["selectors"].items():
        lines.append(f"- `{name}` -> `{row['action']}` ({row['ticket_count']} tickets, stake {row['stake']:.0f})")
    return lines + [""]


def verdict_lines(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload["verdict"]
    return [
        "## Verdict",
        "",
        f"- best_per_play: `{verdict['best_per_play']}`",
        f"- best_portfolio: `{verdict['best_portfolio']}`",
        f"- split_search_helped: `{verdict['split_search_helped']}`",
        f"- xuan5_helped: `{verdict['xuan5_helped']}`",
        f"- recommendation: {verdict['recommendation']}",
        "",
    ]
