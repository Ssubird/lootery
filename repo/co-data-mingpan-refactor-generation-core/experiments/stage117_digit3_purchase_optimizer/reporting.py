"""Markdown reporting for Stage117 digit3 purchase gate optimization."""
from __future__ import annotations

from typing import Any, Mapping


def markdown(payload: Mapping[str, Any]) -> str:
    lines = _header(payload)
    for lottery in payload.get("lotteries") or []:
        lines += _lottery_section(lottery)
    lines += _overall(payload)
    return "\n".join(lines).rstrip() + "\n"


def _header(payload: Mapping[str, Any]) -> list[str]:
    config = payload.get("config") or {}
    return [
        "# Stage117 - Digit3 Purchase Recommendation Optimizer",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- lotteries: `{', '.join(config.get('lotteries') or [])}`",
        f"- tune_periods: `{config.get('tune_periods')}`",
        f"- eval_periods: `{config.get('eval_periods')}`",
        f"- posterior_strength: `{config.get('posterior_strength')}`",
        f"- lower_z: `{config.get('lower_z')}`",
        "",
        "> The purchase decision is optimized on the tune window, then judged on the final OOS window. "
        "NO_BUY is a first-class model output.",
        "",
    ]


def _lottery_section(rep: Mapping[str, Any]) -> list[str]:
    lines = [
        f"## {rep.get('lottery_name')} ({rep.get('lottery')})",
        "",
        f"- history: `{rep.get('first_period')}` .. `{rep.get('latest_period')}` ({rep.get('history_count')} periods)",
        f"- next_target_period: `{rep.get('next_target_period')}`",
        f"- candidate_count: `{rep.get('candidate_count')}`",
        f"- optimized_gate: `{rep.get('verdict', {}).get('optimized_gate')}`",
        "",
    ]
    lines += _forward(rep.get("forward") or {})
    lines += _gate_table(rep.get("gate_rows") or [])
    lines += _verdict(rep.get("verdict") or {})
    return lines


def _forward(row: Mapping[str, Any]) -> list[str]:
    pools = row.get("pools") or {}
    return [
        "### Forward Recommendation",
        "",
        f"- target_period: `{row.get('target_period')}`",
        f"- recommendation: `{row.get('action')}`",
        f"- stake: `{row.get('stake_per_period', 0):.0f}`",
        f"- pools: `{pools.get('hundreds', '')}/{pools.get('tens', '')}/{pools.get('ones', '')}`",
        f"- score: `{row.get('score', 0):+.4f}`",
        "",
    ]


def _gate_table(rows: list[Mapping[str, Any]]) -> list[str]:
    lines = [
        "### Gate Search",
        "",
        "| gate | tune buys | tune ROI | tune net | eval buys | eval ROI | eval net | null p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        tune = row.get("tune") or {}
        eval_row = row.get("eval") or {}
        lines.append(
            f"| `{row.get('name')}` | {tune.get('buy_periods')}/{tune.get('periods')} | "
            f"{tune.get('roi', 0):+.2%} | {tune.get('total_net', 0):+.0f} | "
            f"{eval_row.get('buy_periods')}/{eval_row.get('periods')} | "
            f"{eval_row.get('roi', 0):+.2%} | {eval_row.get('total_net', 0):+.0f} | "
            f"{_null_p(row.get('random_null') or {})} |"
        )
    return lines + [""]


def _verdict(verdict: Mapping[str, Any]) -> list[str]:
    forced = verdict.get("best_forced_shadow") or {}
    return [
        "### Verdict",
        "",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- optimized_gate: `{verdict.get('optimized_gate')}`",
        f"- optimized_eval_net: `{verdict.get('optimized_eval_net', 0):+.0f}`",
        f"- best_forced_shadow: `{forced.get('name')}` eval_net `{forced.get('eval_net', 0):+.0f}`",
        f"- recommendation: {verdict.get('recommendation')}",
        "",
    ]


def _overall(payload: Mapping[str, Any]) -> list[str]:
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
