"""Markdown reporting for Stage116 digit3 dynamic strategy router."""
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
        "# Stage116 - Digit3 Dynamic Positional Strategy Router",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- lotteries: `{', '.join(config.get('lotteries') or [])}`",
        f"- eval_periods: `{config.get('eval_periods')}`",
        f"- pretrain_periods: `{config.get('pretrain_periods')}`",
        f"- candidate budgets: `{', '.join(config.get('budget_tiers') or [])}`",
        "",
        "> Each period chooses the action from prior realised action performance only. "
        "The forward pools are dynamic, not fixed purchase pools.",
        "",
    ]


def _lottery_section(rep: Mapping[str, Any]) -> list[str]:
    lines = [
        f"## {rep.get('lottery_name')} ({rep.get('lottery')})",
        "",
        f"- history: `{rep.get('first_period')}` .. `{rep.get('latest_period')}` ({rep.get('history_count')} periods)",
        f"- next_target_period: `{rep.get('next_target_period')}`",
        f"- candidate_count: `{rep.get('candidate_count')}`",
        "",
    ]
    lines += _selector_table(rep.get("selectors") or {})
    lines += _fixed_table(rep.get("fixed_baselines") or {})
    lines += _forward_table(rep.get("forward_shadow") or {})
    lines += _lottery_verdict(rep.get("verdict") or {})
    return lines


def _selector_table(rows: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = [
        "### Dynamic Selectors",
        "",
        "| selector | buys | tickets/buy | hits | ROI | net | max DD | null p | top action |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows.values():
        null = row.get("random_null") or {}
        top = (row.get("selected_top") or [{}])[0]
        lines.append(
            f"| `{row.get('name')}` | {row.get('buy_periods')}/{row.get('periods')} | "
            f"{row.get('avg_ticket_count_per_buy', 0):.1f} | "
            f"{row.get('hit_count')}/{row.get('buy_periods')} ({row.get('hit_rate_on_buys', 0):.2%}) | "
            f"{row.get('roi', 0):+.2%} | {row.get('total_net', 0):+.0f} | "
            f"{row.get('max_drawdown', 0):.0f} | {_null_p(null)} | "
            f"`{top.get('action', '-')}` ({top.get('count', 0)}) |"
        )
    return lines + [""]


def _fixed_table(rows: Mapping[str, Any]) -> list[str]:
    fixed_rows = rows.get("rows") or []
    lines = [
        "### Fixed Baselines",
        "",
        "| baseline | tickets | hits | ROI | net | action |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in fixed_rows:
        lines.append(
            f"| `{row.get('name')}` | {row.get('avg_ticket_count_per_buy', 0):.1f} | "
            f"{row.get('hit_count')}/{row.get('buy_periods')} ({row.get('hit_rate_on_buys', 0):.2%}) | "
            f"{row.get('roi', 0):+.2%} | {row.get('total_net', 0):+.0f} | "
            f"`{row.get('action', '-')}` |"
        )
    return lines + [""]


def _forward_table(row: Mapping[str, Any]) -> list[str]:
    selectors = row.get("selectors") or {}
    lines = [
        "### Forward Shadow",
        "",
        f"- target_period: `{row.get('target_period')}`",
        "",
        "| selector | action | tickets | stake | 百/十/个 | score |",
        "|---|---|---:|---:|---|---:|",
    ]
    for item in selectors.values():
        pools = item.get("pools") or {}
        lines.append(
            f"| `{item.get('selector')}` | `{item.get('action')}` | {item.get('ticket_count')} | "
            f"{item.get('stake_per_period', 0):.0f} | "
            f"`{pools.get('hundreds', '')}/{pools.get('tens', '')}/{pools.get('ones', '')}` | "
            f"{item.get('score', 0):+.4f} |"
        )
    return lines + [""]


def _lottery_verdict(verdict: Mapping[str, Any]) -> list[str]:
    return [
        "### Lottery Verdict",
        "",
        f"- best_selector: `{verdict.get('best_selector')}`",
        f"- best_selector_roi: `{verdict.get('best_selector_roi', 0):+.2%}`",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- recommendation: {verdict.get('recommendation')}",
        "",
    ]


def _verdict(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload.get("verdict") or {}
    return [
        "## Overall Verdict",
        "",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- recommendation: {verdict.get('recommendation')}",
        f"- known_risk: {verdict.get('known_risk')}",
        "",
    ]


def _null_p(row: Mapping[str, Any]) -> str:
    if row.get("status") == "not_applicable":
        return "-"
    value = row.get("null_p_value")
    return f"{value:.3f}" if isinstance(value, (int, float)) else "-"
