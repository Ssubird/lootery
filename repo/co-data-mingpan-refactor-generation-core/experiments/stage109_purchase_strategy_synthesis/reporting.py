"""Markdown reporting for Stage109 purchase strategy synthesis."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def markdown(payload: Mapping[str, Any]) -> str:
    lines: list[str] = []
    lines.extend(_header(payload))
    lines.extend(_current(payload.get("current") or {}))
    lines.extend(_methods(payload))
    recent_rows = payload.get("recent_10") or ()
    lines.extend(_recent(recent_rows))
    lines.extend(_recent_details(recent_rows))
    lines.extend(_metrics(payload))
    lines.extend(_verdict(payload.get("verdict") or {}))
    return "\n".join(lines).strip() + "\n"


def _header(payload: Mapping[str, Any]) -> list[str]:
    config = payload.get("config") or {}
    return [
        "# Stage109 Purchase Strategy Synthesis",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- recent_periods: `{config.get('recent_periods')}`",
        f"- target_extra_actual: `{config.get('extra_actual_period') or 'none'}`",
        "- scope: Stage106 买/不买 gate + Stage107 微调证据 + Stage108 选5预算打法",
        "",
        "## Core Answer",
        "",
        "这次整合后的实战顺序是：先由 Stage106 判断今天是否值得暴露本金；只有 gate 打开时，才执行 Stage108 的选5预算票。",
        "",
        "默认 10 元买法是 `data_line::two_swap5`，每天 5 张选5；如果愿意扩大到 12 元，则备选 `data_line::halo6`，每天 6 张选5。Stage107 不是单独主推，而是证明“局部微调票里确实有可学信号”，用于解释为什么 Stage108 不再押一张固定 top5。",
        "",
    ]


def _current(current: Mapping[str, Any]) -> list[str]:
    if not current:
        return ["## Current Decision", "", "当前没有可展示的最新期决策。", ""]
    lines = ["## Current Decision", ""]
    action = "不买" if current.get("action") == "skip" else "买"
    lines.append(f"- period: `{current.get('period')}`")
    lines.append(f"- action: **{action}**")
    lines.append(f"- reason: {current.get('reason')}")
    lines.append(f"- primary if gate opens: `{current.get('primary_strategy')}`")
    lines.append(f"- optional 12元: `{current.get('optional_strategy')}`")
    lines.append("")
    lines.extend(_ticket_block("当前 10元候选票", current.get("primary_tickets") or ()))
    lines.extend(_ticket_block("当前 12元候选票", current.get("optional_tickets") or ()))
    return lines


def _ticket_block(title: str, tickets: Sequence[Sequence[int]]) -> list[str]:
    lines = [f"### {title}", ""]
    if not tickets:
        lines.extend(["none", ""])
        return lines
    for index, ticket in enumerate(tickets, start=1):
        lines.append(f"{index}. `{_numbers(ticket)}`")
    lines.append("")
    return lines


def _methods(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Model Methods",
        "",
        "### 1. Stage106 买/不买 Gate",
        "",
        "Stage106 只做一件事：判断今天要不要下注。它不是再扩大号码池，而是在 `data_halo7_c1` 上做因果门控：60 期长窗评分必须为正，8 期短窗评分不能太差，连续亏损不能达到 3 次，8 期回撤不能超过 16。",
        "",
        "它的意义是避免在近期失效段硬买。当前期如果 gate 关闭，页面和主线都必须显示“不买”，同时展示如果硬买会是什么票、会中几个，方便对账但不执行。",
        "",
        "### 2. Stage107 微调信号",
        "",
        "Stage107 研究的是“固定 top5、整体 +1/-1、单槽位微调、one-swap”等局部票能不能被 router 选中。结论不是直接主推 Stage107，而是确认局部微调候选存在非随机的可学结构；因此 Stage108 选用 two-swap / halo 这类小预算覆盖，而不是一注 5 倍。",
        "",
        "### 3. Stage108 选5预算打法",
        "",
        "Stage108 把用户的预算目标转成可回测的票组问题：10 元就是 5 张不同选5，目标不是提高单票 EV，而是缩短选5全中的等待时间。随机 5 张选5约 310.5 期中一次，单票 5 倍仍是约 1550.6 期中一次，所以倍投不能替代多票覆盖。",
        "",
    ]
    return lines


def _recent(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "## Recent 10 Periods",
        "",
        "| period | action | no-buy / buy reason | 10元策略结果 | 12元策略结果 | actual |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(_recent_row(row))
    lines.append("")
    return lines


def _recent_details(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["## Recent 10 Ticket Details", ""]
    for row in rows:
        action = "不买" if row.get("action") == "skip" else "买"
        lines.append(f"### {row.get('period')} · {action}")
        lines.append("")
        lines.append(f"- reason: {row.get('reason')}")
        lines.extend(_strategy_detail("10元 data_line::two_swap5", row.get("primary") or {}))
        lines.extend(_strategy_detail("12元 data_line::halo6", row.get("optional") or {}))
    return lines


def _strategy_detail(title: str, payload: Mapping[str, Any]) -> list[str]:
    lines = [f"- {title}:"]
    rows = payload.get("ticket_hits") or ()
    if not rows:
        lines.append("  - none")
        return lines
    for index, row in enumerate(rows, start=1):
        hit_numbers = _numbers(row.get("hit_numbers") or ())
        hit_label = hit_numbers if hit_numbers else "none"
        lines.append(
            f"  - #{index} `{_numbers(row.get('numbers') or ())}` "
            f"hits={row.get('hits')} hit_numbers=`{hit_label}`"
        )
    lines.append("")
    return lines


def _recent_row(row: Mapping[str, Any]) -> str:
    action = "不买" if row.get("action") == "skip" else "买"
    primary = _eval_summary(row.get("primary") or {})
    optional = _eval_summary(row.get("optional") or {})
    actual = _numbers(row.get("actual") or ())
    reason = str(row.get("reason") or "").replace("|", "/")
    return f"| `{row.get('period')}` | {action} | {reason} | {primary} | {optional} | `{actual}` |"


def _eval_summary(payload: Mapping[str, Any]) -> str:
    ev = payload.get("evaluation") or {}
    if ev.get("pending"):
        return (
            f"`{payload.get('strategy')}` "
            f"票{int(ev.get('ticket_count') or 0)} "
            f"stake={float(ev.get('stake') or 0):.0f} "
            "待开奖"
        )
    return (
        f"`{payload.get('strategy')}` "
        f"票{int(ev.get('ticket_count') or 0)} "
        f"best={int(ev.get('best_hits') or 0)} "
        f"hit5={int(ev.get('hit5') or 0)} "
        f"net={float(ev.get('net') or 0):+.0f}"
    )


def _metrics(payload: Mapping[str, Any]) -> list[str]:
    gate = payload.get("gate_model") or {}
    budget = payload.get("budget_model") or {}
    recent_exec = payload.get("recent_executed_summary") or {}
    lines = [
        "## Key Metrics",
        "",
        "### Gate Model",
        "",
        "| policy | bet | skip | stake | net | no-top ROI | max DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in gate.get("metrics") or ():
        lines.append(_gate_metric_row(row))
    lines.extend(
        [
            "",
            "### Budget Model",
            "",
            "| strategy | window | tickets/day | stake | net | ROI | hit5 | max hit5 gap |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in budget.get("selected_metrics") or ():
        lines.append(_budget_metric_row(row))
    lines.extend(
        [
            "",
            "### Recent 10 Executed By Gate",
            "",
            f"- executed periods: `{recent_exec.get('executed_periods')}`",
            f"- skipped periods: `{recent_exec.get('skipped_periods')}`",
            f"- executed stake: `{recent_exec.get('stake')}`",
            f"- executed net: `{recent_exec.get('net')}`",
            "",
        ]
    )
    return lines


def _gate_metric_row(row: Mapping[str, Any]) -> str:
    return (
        f"| `{row.get('name')}` | {row.get('bet_periods')} | {row.get('skipped_periods')} | "
        f"{float(row.get('total_stake') or 0):.0f} | {float(row.get('total_net') or 0):+.0f} | "
        f"{float(row.get('no_top_roi') or 0) * 100:+.2f}% | {float(row.get('max_drawdown') or 0):.0f} |"
    )


def _budget_metric_row(row: Mapping[str, Any]) -> str:
    return (
        f"| `{row.get('name')}` | {row.get('window')} | {float(row.get('avg_tickets') or 0):.0f} | "
        f"{float(row.get('total_stake') or 0):.0f} | {float(row.get('total_net') or 0):+.0f} | "
        f"{float(row.get('roi') or 0) * 100:+.2f}% | {row.get('hit5_periods')} | {row.get('max_hit5_gap')} |"
    )


def _verdict(verdict: Mapping[str, Any]) -> list[str]:
    return [
        "## Verdict",
        "",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- recommendation: {verdict.get('recommendation')}",
        f"- promotion_reason: {verdict.get('promotion_reason')}",
        "",
    ]


def _numbers(numbers: Sequence[int]) -> str:
    return "-".join(f"{int(number):02d}" for number in numbers)
