"""Markdown reporting for Stage119 multi-play adaptive prediction."""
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
        "# Stage119 - Multi-Play Adaptive Prediction",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- lotteries: `{', '.join(config.get('lotteries') or [])}`",
        f"- tune_periods: `{config.get('tune_periods')}`",
        f"- eval_periods: `{config.get('eval_periods')}`",
        "",
        "> Each lottery/play uses a dedicated adapter. Keno8 xuan-style hit-count logic is not reused for 3D, PL5, SSQ, DLT, or 7LC.",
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
    lines += _table(rep.get("top_by_tune") or [])
    lines += _verdict(rep.get("verdict") or {})
    return lines


def _forward(row: Mapping[str, Any]) -> list[str]:
    return [
        "### Forward Prediction",
        "",
        f"- target_period: `{row.get('target_period')}`",
        f"- play: `{row.get('play')}`",
        f"- action: `{row.get('action')}`",
        f"- stake: `¥{row.get('stake_per_period', 0):.0f}`",
        f"- tickets: `{row.get('ticket_count')}`",
        f"- pools: `{_pool_text(row.get('pools') or {})}`",
        f"- preview: `{', '.join((row.get('ticket_preview') or [])[:40])}`",
        "",
    ]


def _table(rows: list[Mapping[str, Any]]) -> list[str]:
    lines = [
        "### Top By Tune",
        "",
        "| candidate | play | tickets | tune ROI | tune net | OOS ROI | OOS net | OOS hits |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        tune = row.get("tune") or {}
        eval_row = row.get("eval") or {}
        lines.append(
            f"| `{row.get('name')}` | {row.get('play')} | {row.get('ticket_count')} | "
            f"{tune.get('roi', 0):+.2%} | {tune.get('total_net', 0):+.0f} | "
            f"{eval_row.get('roi', 0):+.2%} | {eval_row.get('total_net', 0):+.0f} | "
            f"{eval_row.get('hit_count', 0)}/{eval_row.get('periods', 0)} |"
        )
    return lines + [""]


def _verdict(verdict: Mapping[str, Any]) -> list[str]:
    return [
        "### Verdict",
        "",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- selected_eval_roi: `{verdict.get('selected_eval_roi', 0):+.2%}`",
        f"- selected_eval_net: `{verdict.get('selected_eval_net', 0):+.0f}`",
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


def _pool_text(pools: Mapping[str, Any]) -> str:
    return " / ".join(f"{key}={value}" for key, value in pools.items())
