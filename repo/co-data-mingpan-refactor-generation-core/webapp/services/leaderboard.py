"""Strategy / user-bet leaderboard (claude_方案 v7 §3.5, pro §5).

Multi-window leaderboard with z-score normalization + drawdown_roi.
- Strategy leaderboard reads from registry-promoted artifacts (e.g. policy variants
  in stage33b reports)
- User-bet leaderboard ranks settled bets by ROI within last 30 periods
"""
from __future__ import annotations

import statistics
from typing import Any

from webapp.config import BET_OUTCOME_JOIN_PERIODS
from webapp.services import bets_log, prediction_log


def _net_profit(row: dict[str, Any]) -> float:
    return float(row.get("portfolio_net_profit") or row.get("main_net_profit") or 0.0)


def prediction_strategy_leaderboard(window: int = 60) -> list[dict[str, Any]]:
    """Rank past predictions (decisions logged via prediction_log) over last `window`
    settled periods. Sort by net_profit desc."""
    rows = prediction_log.list_filtered(window=window, sort="period_desc")
    settled = [r for r in rows if r.get("actual_numbers")]
    ranked = []
    for r in settled:
        ticket = (r.get("main") or {}).get("ticket")
        if not ticket:
            continue
        ranked.append(
            {
                "period": r.get("period"),
                "ticket": ticket,
                "policy": (r.get("main") or {}).get("policy"),
                "hits": r.get("main_hits"),
                "net_profit": _net_profit(r),
            }
        )
    ranked.sort(key=lambda x: x["net_profit"], reverse=True)
    return ranked


def user_bet_leaderboard(window: int = BET_OUTCOME_JOIN_PERIODS) -> list[dict[str, Any]]:
    """Rank user's settled bets by ROI within last `window` periods."""
    enriched = bets_log.list_enriched(window=window)
    settled = [
        b
        for b in enriched
        if b.get("actual_numbers") and b.get("purchase_status") == "accepted"
    ]
    ranked = []
    for b in settled:
        total_stake = float(b.get("total_stake") or 0)
        if total_stake <= 0:
            continue
        ranked.append(
            {
                "bet_id": b.get("bet_id"),
                "period": b.get("period"),
                "tickets": b.get("tickets"),
                "total_stake": total_stake,
                "total_payout": b.get("total_payout"),
                "net_profit": b.get("net_profit"),
                "roi": (b.get("net_profit") or 0) / total_stake,
                "hit5_count": b.get("hit5_count", 0),
                "hit4_count": b.get("hit4_count", 0),
            }
        )
    ranked.sort(key=lambda x: x["roi"], reverse=True)
    return ranked


def policy_aggregate(window: int = 60) -> list[dict[str, Any]]:
    """Group prediction_log rows by policy name within last `window` settled periods,
    return per-policy hit-rate + ROI summary."""
    rows = prediction_log.list_filtered(window=window, sort="period_desc")
    settled = [r for r in rows if r.get("actual_numbers")]
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in settled:
        policy = (r.get("main") or {}).get("policy") or "unknown"
        groups.setdefault(policy, []).append(r)
    results = []
    for policy, items in groups.items():
        nets = [_net_profit(r) for r in items]
        hits = [int(r.get("main_hits") or 0) for r in items]
        hit4_plus = sum(1 for h in hits if h >= 4)
        results.append(
            {
                "policy": policy,
                "n_periods": len(items),
                "hit4_plus": hit4_plus,
                "mean_net": statistics.mean(nets) if nets else 0.0,
                "total_net": sum(nets),
            }
        )
    results.sort(key=lambda x: x["total_net"], reverse=True)
    return results
