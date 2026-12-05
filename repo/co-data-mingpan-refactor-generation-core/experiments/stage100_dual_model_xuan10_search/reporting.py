"""Markdown reporting for Stage100 dual-model xuan10 search."""

from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    lines += inventory_table(payload)
    lines += yield_table(payload)
    lines += jackpot_table(payload)
    lines += jackpot_by_play_table(payload)
    lines += block_table("Yield Block Audit", payload["yield_model"]["block_audit"])
    lines += block_table("Jackpot Block Audit", payload["jackpot_model"]["best_block_audit"])
    lines += forward_lines(payload)
    lines += verdict_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    config = payload["config"]
    return [
        "# Stage100 - Dual Model Xuan10 Search",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{scope['eval_first_period']}` to `{scope['eval_last_period']}`",
        f"- actions: `{config['action_count']}`",
        f"- plays: `{', '.join(config['plays'])}`",
        f"- note: `{config['top_prize_note']}`",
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


def yield_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Yield Model",
        "",
        "| selector | bet periods | stake | net | ROI | no-large-top ROI | max DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["yield_model"]["portfolios"].values():
        lines.append(summary_row(row))
    best = payload["yield_model"]["best_portfolio"]
    return lines + ["", f"- best_yield: `{best['name']}`", ""]


def jackpot_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Jackpot Model",
        "",
        "| play | rule | bet periods | stake | net | ROI | no-large-top ROI | high-tier | large-top | exact-top | max DD |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["jackpot_model"]["top_rules"]:
        lines.append(
            f"| `{row['play']}` | `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | {row['no_large_top_roi']:+.2%} | "
            f"{row['high_tier_events']} | {row['large_top_events']} | {row['exact_top_events']} | {row['max_drawdown']:.0f} |"
        )
    best = payload["jackpot_model"]["best_rule"]
    return lines + ["", f"- best_jackpot: `{best['play']}::{best['name']}`", ""]


def jackpot_by_play_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Jackpot By-Play Best",
        "",
        "| play | rule | bet periods | stake | net | ROI | no-large-top ROI | high-tier | large-top | exact-top |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for play, row in payload["jackpot_model"]["by_play_best"].items():
        lines.append(
            f"| `{play}` | `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | {row['no_large_top_roi']:+.2%} | "
            f"{row['high_tier_events']} | {row['large_top_events']} | {row['exact_top_events']} |"
        )
    return lines + [""]


def summary_row(row: Mapping[str, Any]) -> str:
    return (
        f"| `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
        f"{row['total_net']:+.0f} | {row['roi']:+.2%} | "
        f"{row['no_large_top_roi']:+.2%} | {row['max_drawdown']:.0f} |"
    )


def block_table(title: str, rows: Any) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| block | period range | stake | net | ROI | max DD |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['block']} | `{row['first_period']}-{row['last_period']}` | "
            f"{row['total_stake']:.0f} | {row['total_net']:+.0f} | "
            f"{row['roi']:+.2%} | {row['max_drawdown']:.0f} |"
        )
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    lines = ["## Forward Models", ""]
    for name, row in payload["forward_models"].items():
        lines.append(f"- `{name}` -> `{row['action']}` ({row['ticket_count']} tickets, stake {row['stake']:.0f})")
    return lines + [""]


def verdict_lines(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload["verdict"]
    return [
        "## Verdict",
        "",
        f"- yield_model: `{verdict['yield_model']}`",
        f"- jackpot_model: `{verdict['jackpot_model']}`",
        f"- xuan10_selected: `{verdict['xuan10_selected']}`",
        f"- recommendation: {verdict['recommendation']}",
        "",
    ]
