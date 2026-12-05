"""Markdown reporting for Stage114 digit3 positional fushi."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def markdown(payload: Mapping[str, Any]) -> str:
    lines = _header(payload)
    for lottery in payload.get("lotteries") or ():
        lines += _lottery_section(lottery)
    lines += _verdict(payload)
    return "\n".join(lines).rstrip() + "\n"


def _header(payload: Mapping[str, Any]) -> list[str]:
    config = payload.get("config") or {}
    return [
        "# Stage114 - Digit3 Positional Fushi Audit",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- lotteries: `{', '.join(config.get('lotteries') or [])}`",
        f"- recent_periods: `{config.get('recent_periods')}`",
        f"- long_periods: `{config.get('long_periods')}`",
        "",
        "> Focused on 福彩3D / 排列三 直选定位复式. A hit means 百/十/个位 all land in their own candidate pools.",
        "",
        "## User Fixed Ticket",
        "",
        "- 百位: `0256`",
        "- 十位: `13597`",
        "- 个位: `01368`",
        "- tickets: `100` · stake/period: `200` · prize on hit: `1040`",
        "- random hit rate: `10.0000%` · breakeven hit rate: `19.2308%`",
        "",
    ]


def _lottery_section(rep: Mapping[str, Any]) -> list[str]:
    lines = [
        f"## {rep.get('lottery_name')} ({rep.get('lottery')})",
        "",
        f"- history: `{rep.get('first_period')}` .. `{rep.get('latest_period')}` ({rep.get('history_count')} periods)",
        f"- next_target_period: `{rep.get('next_target_period')}`",
        "",
    ]
    lines += _window_table("Full / Recent Windows - User Fixed", rep.get("user_fixed_windows") or ())
    lines += _strategy_table("Recent Strategy Comparison", rep.get("recent_top") or ())
    lines += _strategy_table("Long Strategy Comparison", rep.get("long_top") or ())
    lines += _forward(rep.get("forward") or {})
    return lines


def _window_table(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| window | periods | hits | hit rate | net | ROI | lift vs random | longest miss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['window']}` | {row['periods']} | {row['hit_count']} | "
            f"{row['hit_rate']:.4%} | {row['total_net']:+.0f} | "
            f"{row['roi']:+.2%} | {row['lift_vs_random']:+.2%} | {row['longest_miss_streak']} |"
        )
    return lines + [""]


def _strategy_table(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| rank | strategy | periods | hits | hit rate | net | ROI | null p | longest miss |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows[:12], start=1):
        null_p = row.get("null_p_value")
        null_s = f"{null_p:.3f}" if isinstance(null_p, (int, float)) else "-"
        lines.append(
            f"| {index} | `{row['strategy']}` | {row['periods']} | {row['hit_count']} | "
            f"{row['hit_rate']:.4%} | {row['total_net']:+.0f} | {row['roi']:+.2%} | "
            f"{null_s} | {row['longest_miss_streak']} |"
        )
    return lines + [""]


def _forward(forward: Mapping[str, Any]) -> list[str]:
    lines = [
        "### Forward Pools",
        "",
        "| strategy | 百位 | 十位 | 个位 | tickets | stake |",
        "|---|---|---|---|---:|---:|",
    ]
    for name, row in forward.items():
        pools = row.get("pools") or {}
        lines.append(
            f"| `{name}` | `{pools.get('hundreds')}` | `{pools.get('tens')}` | "
            f"`{pools.get('ones')}` | {row.get('ticket_count')} | {row.get('stake'):.0f} |"
        )
    return lines + [""]


def _verdict(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload.get("verdict") or {}
    return [
        "## Verdict",
        "",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- recommendation: {verdict.get('recommendation')}",
        f"- user_fixed_verdict: {verdict.get('user_fixed_verdict')}",
        "",
    ]
