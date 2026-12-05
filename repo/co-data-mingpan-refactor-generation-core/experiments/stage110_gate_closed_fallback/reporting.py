"""Markdown reporting for Stage110 gate-closed fallback."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def markdown(payload: Mapping[str, Any]) -> str:
    lines: list[str] = []
    lines.extend(_header(payload))
    lines.extend(_current(payload.get("current") or {}))
    lines.extend(_metrics(payload.get("policy_metrics") or ()))
    lines.extend(_recent(payload.get("recent_10") or ()))
    lines.extend(_verdict(payload.get("verdict") or {}))
    return "\n".join(lines).strip() + "\n"


def _header(payload: Mapping[str, Any]) -> list[str]:
    config = payload.get("config") or {}
    return [
        "# Stage110 Gate-Closed Fallback",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- target_extra_actual: `{config.get('extra_actual_period') or 'none'}`",
        "- question: Stage106 gate 关闭以后，能不能切换玩法/来源/小预算票，而不是直接不买？",
        "",
        "## Core Answer",
        "",
        "Stage110 不改变 Stage106 的一级 gate，而是在 gate 关闭的期里单独搜索 fallback。候选包括选3/4小票、选5微调票、选7/8邻号票，以及 10元/12元预算上限下的 rolling-score router。",
        "",
    ]


def _current(current: Mapping[str, Any]) -> list[str]:
    lines = ["## Current Fallback Check", ""]
    if not current:
        lines.extend(["当前没有 forward 结果。", ""])
        return lines
    lines.append(f"- period: `{current.get('period')}`")
    lines.append(f"- gate_action: `{current.get('gate_action')}`")
    if current.get("actual_available") is False:
        lines.append("- actual: `pending`（最新预测期未开奖，仅展示 fallback 候选票）")
    for row in current.get("policy_rows") or ():
        net = "待开奖" if row.get("actual_available") is False else f"{float(row.get('net') or 0):+.0f}"
        lines.append(
            f"- `{row.get('policy')}`: action=`{row.get('action')}`, "
            f"stake={float(row.get('stake') or 0):.0f}, net={net}, "
            f"selected={row.get('selected_arms') or []}"
        )
    lines.append("")
    return lines


def _metrics(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "## Policy Metrics On Gate-Closed Periods",
        "",
        "| policy | closed periods | bet | skip | stake | net | ROI | no-top net | no-top ROI | best hits avg | max DD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row.get('name')}` | {row.get('periods')} | {row.get('bet_periods')} | "
            f"{row.get('skipped_periods')} | {float(row.get('total_stake') or 0):.0f} | "
            f"{float(row.get('total_net') or 0):+.0f} | {float(row.get('roi') or 0) * 100:+.2f}% | "
            f"{float(row.get('total_net_no_top') or 0):+.0f} | {float(row.get('no_top_roi') or 0) * 100:+.2f}% | "
            f"{float(row.get('avg_best_hits') or 0):.2f} | {float(row.get('max_drawdown') or 0):.0f} |"
        )
    lines.append("")
    return lines


def _recent(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "## Recent 10 Fallback Decisions",
        "",
        "| period | gate | best fallback | selected tickets | best hits | net | reason |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for row in rows:
        best = row.get("best_policy_row") or {}
        lines.append(
            f"| `{row.get('period')}` | {row.get('gate_action')} | `{best.get('policy') or 'none'}` | "
            f"{_tickets(best.get('tickets') or ())} | {float(best.get('best_hits') or 0):.0f} | "
            f"{float(best.get('net') or 0):+.0f} | {best.get('reason') or ''} |"
        )
    lines.append("")
    return lines


def _verdict(verdict: Mapping[str, Any]) -> list[str]:
    return [
        "## Verdict",
        "",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- best_policy: `{verdict.get('best_policy')}`",
        f"- recommendation: {verdict.get('recommendation')}",
        f"- reason: {verdict.get('reason')}",
        "",
    ]


def _tickets(tickets: Sequence[Mapping[str, Any]]) -> str:
    if not tickets:
        return "`none`"
    rendered = []
    for ticket in tickets[:3]:
        numbers = "-".join(f"{int(number):02d}" for number in ticket.get("numbers") or ())
        hits = (
            "pending"
            if ticket.get("pending")
            else "-".join(f"{int(number):02d}" for number in ticket.get("hit_numbers") or ()) or "none"
        )
        rendered.append(f"{numbers}(hit {hits})")
    return "`" + " / ".join(rendered) + "`"
