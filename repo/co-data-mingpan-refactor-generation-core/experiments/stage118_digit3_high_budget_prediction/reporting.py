"""Markdown reporting for Stage118 high-budget digit3 prediction."""
from __future__ import annotations

from typing import Any, Mapping

from experiments.stage118_digit3_high_budget_prediction.model import FORWARD_TICKET_PREVIEW


def markdown(payload: Mapping[str, Any]) -> str:
    lines = _header(payload)
    for lottery in payload.get("lotteries") or []:
        lines += _lottery_section(lottery)
    lines += _overall(payload)
    return "\n".join(lines).rstrip() + "\n"


def _header(payload: Mapping[str, Any]) -> list[str]:
    config = payload.get("config") or {}
    return [
        "# Stage118 - Digit3 High-Budget Prediction Experiment",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- lotteries: `{', '.join(config.get('lotteries') or [])}`",
        f"- tune_periods: `{config.get('tune_periods')}`",
        f"- eval_periods: `{config.get('eval_periods')}`",
        f"- budgets: `{', '.join(config.get('budget_tiers') or [])}`",
        "",
        "> This experiment predicts positional fushi pools under higher budgets. "
        "The chosen configuration is selected on tune history, then audited on final OOS.",
        "",
    ]


def _lottery_section(rep: Mapping[str, Any]) -> list[str]:
    selected = rep.get("selected") or {}
    lines = [
        f"## {rep.get('lottery_name')} ({rep.get('lottery')})",
        "",
        f"- history: `{rep.get('first_period')}` .. `{rep.get('latest_period')}` ({rep.get('history_count')} periods)",
        f"- next_target_period: `{rep.get('next_target_period')}`",
        f"- candidate_count: `{rep.get('candidate_count')}`",
        f"- selected: `{selected.get('name')}`",
        "",
    ]
    lines += _forward(rep.get("forward") or {})
    lines += _candidate_table(rep.get("top_by_tune") or [])
    lines += _verdict(rep.get("verdict") or {})
    return lines


def _forward(row: Mapping[str, Any]) -> list[str]:
    pools = row.get("pools") or {}
    tickets = row.get("ticket_preview") or []
    return [
        "### Forward Prediction",
        "",
        f"- target_period: `{row.get('target_period')}`",
        f"- action: `{row.get('action')}`",
        f"- stake: `¥{row.get('stake_per_period', 0):.0f}`",
        f"- tickets: `{row.get('ticket_count')}`",
        f"- 百/十/个: `{pools.get('hundreds', '')}/{pools.get('tens', '')}/{pools.get('ones', '')}`",
        f"- preview ({min(len(tickets), FORWARD_TICKET_PREVIEW)}): `{', '.join(tickets[:FORWARD_TICKET_PREVIEW])}`",
        "",
    ]


def _candidate_table(rows: list[Mapping[str, Any]]) -> list[str]:
    lines = [
        "### Top Tune Candidates",
        "",
        "| candidate | tickets | tune hits | tune ROI | tune net | OOS hits | OOS ROI | OOS net | null p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        tune = row.get("tune") or {}
        eval_row = row.get("eval") or {}
        null = row.get("random_null") or {}
        lines.append(
            f"| `{row.get('name')}` | {row.get('ticket_count')} | "
            f"{tune.get('hit_count')}/{tune.get('periods')} | {tune.get('roi', 0):+.2%} | {tune.get('total_net', 0):+.0f} | "
            f"{eval_row.get('hit_count')}/{eval_row.get('periods')} | {eval_row.get('roi', 0):+.2%} | {eval_row.get('total_net', 0):+.0f} | "
            f"{_null_p(null)} |"
        )
    return lines + [""]


def _verdict(verdict: Mapping[str, Any]) -> list[str]:
    return [
        "### Verdict",
        "",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- selected_eval_net: `{verdict.get('selected_eval_net', 0):+.0f}`",
        f"- selected_eval_roi: `{verdict.get('selected_eval_roi', 0):+.2%}`",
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
    value = row.get("null_p_value")
    return f"{value:.3f}" if isinstance(value, (int, float)) else "-"
