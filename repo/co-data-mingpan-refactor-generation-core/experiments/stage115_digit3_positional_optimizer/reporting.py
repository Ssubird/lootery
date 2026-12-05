"""Markdown reporting for Stage115 digit3 positional optimizer."""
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
        "# Stage115 - Digit3 Positional Fushi Optimizer",
        "",
        f"- generated_at: `{payload.get('generated_at')}`",
        f"- lotteries: `{', '.join(config.get('lotteries') or [])}`",
        f"- train_periods: `{config.get('train_periods')}`",
        f"- holdout_periods: `{config.get('holdout_periods')}`",
        f"- budgets: `{', '.join(config.get('budget_tiers') or [])}`",
        "",
        "> Searches 福彩3D / 排列三 百十个位定位直选复式 under fixed ticket budgets. "
        "Every pool is built walk-forward from prior draws only.",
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
    lines += _recommendation_table(rep.get("recommendations") or ())
    lines += _top_table("Top Holdout Candidates", rep.get("top_holdout") or ())
    lines += _baseline(rep.get("user_fixed") or {})
    return lines


def _recommendation_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "### Budget Recommendations",
        "",
        "| tier | candidate | widths | tickets | holdout hit | holdout ROI | recent ROI | long ROI | bonf p | forward 百/十/个 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(_candidate_line(row, include_tier=True))
    return lines + [""]


def _top_table(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| tier | candidate | widths | tickets | holdout hit | holdout ROI | recent ROI | long ROI | bonf p | forward 百/十/个 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows[:16]:
        lines.append(_candidate_line(row, include_tier=True))
    return lines + [""]


def _candidate_line(row: Mapping[str, Any], *, include_tier: bool) -> str:
    holdout = row.get("holdout") or {}
    recent = row.get("recent") or {}
    long = row.get("long") or {}
    pools = row.get("forward_pools") or {}
    tier = f"`{row.get('tier')}`" if include_tier else ""
    bonf = row.get("holdout_bonferroni_p")
    bonf_s = f"{bonf:.3f}" if isinstance(bonf, (int, float)) else "-"
    return (
        f"| {tier} | `{row.get('name')}` | `{row.get('widths_label')}` | "
        f"{row.get('ticket_count')} | {holdout.get('hit_count')}/{holdout.get('periods')} "
        f"({holdout.get('hit_rate', 0):.2%}) | {holdout.get('roi', 0):+.2%} | "
        f"{recent.get('roi', 0):+.2%} | {long.get('roi', 0):+.2%} | {bonf_s} | "
        f"`{pools.get('hundreds')}/{pools.get('tens')}/{pools.get('ones')}` |"
    )


def _baseline(row: Mapping[str, Any]) -> list[str]:
    if not row:
        return []
    holdout = row.get("holdout") or {}
    recent = row.get("recent") or {}
    long = row.get("long") or {}
    return [
        "### User Example Baseline",
        "",
        "| candidate | widths | tickets | holdout hit | holdout ROI | recent ROI | long ROI | forward 百/十/个 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        (
            f"| `{row.get('name')}` | `{row.get('widths_label')}` | {row.get('ticket_count')} | "
            f"{holdout.get('hit_count')}/{holdout.get('periods')} ({holdout.get('hit_rate', 0):.2%}) | "
            f"{holdout.get('roi', 0):+.2%} | {recent.get('roi', 0):+.2%} | {long.get('roi', 0):+.2%} | "
            f"`{(row.get('forward_pools') or {}).get('hundreds')}/"
            f"{(row.get('forward_pools') or {}).get('tens')}/"
            f"{(row.get('forward_pools') or {}).get('ones')}` |"
        ),
        "",
    ]


def _verdict(payload: Mapping[str, Any]) -> list[str]:
    verdict = payload.get("verdict") or {}
    return [
        "## Verdict",
        "",
        f"- production_allowed: `{verdict.get('production_allowed')}`",
        f"- recommendation: {verdict.get('recommendation')}",
        f"- known_risk: {verdict.get('known_risk')}",
        "",
    ]
