"""Markdown reporting for Stage103 multi-action portfolio audit."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    lines += metrics_table(payload)
    lines += block_table(payload)
    lines += forward_lines(payload)
    lines += detail_note(payload)
    lines += verdict_lines(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    config = payload["config"]
    return [
        "# Stage103 - Multi-Action Portfolio Audit",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- eval: `{scope['eval_first_period']}` to `{scope['eval_last_period']}`",
        f"- action_count: `{config['action_count']}`",
        f"- plays: `{', '.join(config['plays'])}`",
        f"- ticket_dedup: {config['ticket_dedup']}",
        "",
    ]


def metrics_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Portfolio Metrics",
        "",
        "| policy | bet | stake | net | ROI | no-top net | no-top ROI | avg actions | avg tickets | ge4 | ge5 | max DD | best net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["portfolio_metrics"].values():
        lines.append(
            f"| `{row['name']}` | {row['bet_periods']} | {row['total_stake']:.0f} | "
            f"{row['total_net']:+.0f} | {row['roi']:+.2%} | "
            f"{row['total_net_no_large_top']:+.0f} | {row['no_large_top_roi']:+.2%} | "
            f"{row['avg_actions_active']:.2f} | {row['avg_tickets_active']:.2f} | "
            f"{row['ge4_periods']} | {row['ge5_periods']} | {row['max_drawdown']:.0f} | "
            f"{row['best_period_net']:+.0f} |"
        )
    return lines + [""]


def block_table(payload: Mapping[str, Any]) -> list[str]:
    names = (
        "single_dual_model",
        "yield_top_budget5",
        "yield_top_budget10",
        "yield_one_per_play_budget20",
        "mix_yield_jackpot_budget20",
        "jackpot_tail_budget20",
    )
    lines = [
        "## Block Audit",
        "",
        "| policy | block | period range | stake | net | ROI | no-top ROI | ge4 | ge5 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        for row in payload["block_audit"][name]:
            lines.append(
                f"| `{name}` | {row['block']} | `{row['first_period']}-{row['last_period']}` | "
                f"{row['total_stake']:.0f} | {row['total_net']:+.0f} | "
                f"{row['roi']:+.2%} | {row['no_large_top_roi']:+.2%} | "
                f"{row['ge4_periods']} | {row['ge5_periods']} |"
            )
    return lines + [""]


def forward_lines(payload: Mapping[str, Any]) -> list[str]:
    forward = payload["forward_portfolios"]
    lines = [
        "## Forward Portfolios",
        "",
        f"- target: `{forward['target']}`",
        "",
    ]
    names = (
        "single_dual_model",
        "yield_top_budget5",
        "yield_top_budget10",
        "yield_one_per_play_budget20",
        "mix_yield_jackpot_budget20",
        "jackpot_tail_budget20",
    )
    for name in names:
        row = forward["portfolios"][name]
        lines += forward_portfolio(name, row)
    return lines


def forward_portfolio(name: str, row: Mapping[str, Any]) -> list[str]:
    lines = [
        f"### `{name}`",
        "",
        f"- actions: `{len(row['actions'])}`",
        f"- tickets: `{row['ticket_count']}`",
        f"- stake: `{row['stake']:.0f}`",
        f"- action_names: `{'; '.join(row['actions'])}`",
    ]
    for play, tickets in row["tickets_by_play"].items():
        lines.append(f"- `{play}`: {format_tickets(tickets)}")
    return lines + [""]


def format_tickets(tickets: Sequence[Sequence[int]]) -> str:
    return "; ".join(" ".join(f"{number:02d}" for number in ticket) for ticket in tickets)


def detail_note(payload: Mapping[str, Any]) -> list[str]:
    output_dir = payload["config"]["output_dir"]
    return [
        "## Period Details",
        "",
        f"- csv: `{output_dir}/stage103_period_details.csv`",
        "- contains policy, period, actions, stake, net, no-top net, best_hits, ticket_count, hit_numbers.",
        "",
    ]


def verdict_lines(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload["verdict"]
    return [
        "## Verdict",
        "",
        f"- production_allowed: `{verdict['production_allowed']}`",
        f"- best_no_large_top_policy: `{verdict['best_no_large_top_policy']}`",
        f"- best_no_large_top_roi: `{verdict['best_no_large_top_roi']:+.2%}`",
        f"- beat_single_dual_no_large_top: `{verdict['beat_single_dual_no_large_top']}`",
        f"- recommendation: {verdict['recommendation']}",
        "",
    ]
