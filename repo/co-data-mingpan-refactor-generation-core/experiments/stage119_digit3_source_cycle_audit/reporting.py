"""Markdown reporting for Stage119 digit3 source/cycle audit."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def markdown(payload: Mapping[str, Any]) -> str:
    lines = header(payload)
    for lottery in payload.get("lotteries") or ():
        lines += lottery_section(lottery)
    lines += overall(payload)
    return "\n".join(lines).rstrip() + "\n"


def header(payload: Mapping[str, Any]) -> list[str]:
    config = payload.get("config") or {}
    return [
        "# Stage119 - Digit3 Source / Cycle Indicator Audit",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- lotteries: `{', '.join(config.get('lotteries') or [])}`",
        f"- tune_periods: `{config.get('tune_periods')}`",
        f"- eval_periods: `{config.get('eval_periods')}`",
        f"- source_count: `{config.get('source_count')}`",
        "",
        "> Tests whether short-window wave/cycle indicators survive from tune into final OOS. "
        "Candidates are selected by tune only; eval tables are diagnostics.",
        "",
    ]


def lottery_section(rep: Mapping[str, Any]) -> list[str]:
    selected = rep.get("selected") or {}
    lines = [
        f"## {rep.get('lottery_name')} ({rep.get('lottery')})",
        "",
        f"- history: `{rep.get('first_period')}` .. `{rep.get('latest_period')}` ({rep.get('history_count')} periods)",
        f"- next_target_period: `{rep.get('next_target_period')}`",
        f"- candidate_count: `{rep.get('candidate_count')}`",
        f"- selected_by_tune: `{selected.get('name')}`",
        "",
    ]
    lines += forward(rep.get("forward") or {})
    lines += candidate_table("Top Tune Candidates", rep.get("top_by_tune") or ())
    lines += candidate_table("Top Eval Diagnostics", rep.get("top_by_eval_diagnostic") or ())
    lines += source_table(rep.get("source_family_audit") or ())
    lines += verdict(rep.get("verdict") or {})
    return lines


def forward(row: Mapping[str, Any]) -> list[str]:
    pools = row.get("pools") or {}
    return [
        "### Forward Shadow",
        "",
        f"- target_period: `{row.get('target_period')}`",
        f"- action: `{row.get('action')}`",
        f"- stake: `¥{row.get('stake_per_period', 0):.0f}`",
        f"- tickets: `{row.get('ticket_count')}`",
        f"- 百/十/个: `{pools.get('hundreds', '')}/{pools.get('tens', '')}/{pools.get('ones', '')}`",
        "",
    ]


def candidate_table(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| candidate | tickets | tune hit | tune ROI | eval hit | eval ROI | eval net | eval bonf |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        tune = row.get("tune") or {}
        eval_row = row.get("eval") or {}
        lines.append(
            f"| `{row.get('name')}` | {row.get('ticket_count')} | "
            f"{tune.get('hit_count')}/{tune.get('periods')} ({tune.get('hit_rate', 0):.2%}) | "
            f"{tune.get('roi', 0):+.2%} | "
            f"{eval_row.get('hit_count')}/{eval_row.get('periods')} ({eval_row.get('hit_rate', 0):.2%}) | "
            f"{eval_row.get('roi', 0):+.2%} | {eval_row.get('total_net', 0):+.0f} | "
            f"{row.get('eval_bonferroni_p', 0):.3f} |"
        )
    return lines + [""]


def source_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "### Source Family Audit",
        "",
        "| family | top eval ROI | top eval lift | candidate |",
        "|---|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row.get('family')}` | {row.get('top_eval_roi', 0):+.2%} | "
            f"{row.get('top_eval_lift', 0):+.2%} | `{row.get('candidate')}` |"
        )
    return lines + [""]


def verdict(row: Mapping[str, Any]) -> list[str]:
    return [
        "### Verdict",
        "",
        f"- production_allowed: `{row.get('production_allowed')}`",
        f"- selected_eval_roi: `{row.get('selected_eval_roi', 0):+.2%}`",
        f"- selected_eval_net: `{row.get('selected_eval_net', 0):+.0f}`",
        f"- selected_eval_bonferroni_p: `{row.get('selected_eval_bonferroni_p', 0):.3f}`",
        f"- recommendation: {row.get('recommendation')}",
        "",
    ]


def overall(payload: Mapping[str, Any]) -> list[str]:
    row = payload.get("verdict") or {}
    return [
        "## Overall Verdict",
        "",
        f"- production_allowed: `{row.get('production_allowed')}`",
        f"- recommendation: {row.get('recommendation')}",
        f"- known_risk: {row.get('known_risk')}",
        "",
    ]
