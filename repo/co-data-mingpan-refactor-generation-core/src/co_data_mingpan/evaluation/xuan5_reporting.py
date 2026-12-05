"""Xuan5 ticket policy reporting / evaluation helpers."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any, Mapping, Sequence

from co_data_mingpan.evaluation.roi import BASE_STAKE, PAYOUT_TABLES, evaluate_tickets, hit_count
from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.evaluation.xuan5_ticket_math import (
    TICKET_SIZE,
    histogram,
    max_drawdown,
    rate,
    ratio,
    sum_float,
)

PLAY = "xuan5"


def evaluate_decision(decision, actual: frozenset[int], multiplier: int) -> dict[str, Any]:
    evaluation = evaluate_tickets((decision.ticket,), actual, play=PLAY, multiplier=multiplier)
    hits = hit_count(decision.ticket, actual)
    hit5_gross = PAYOUT_TABLES[PLAY][TICKET_SIZE] * int(multiplier) if hits == TICKET_SIZE else 0.0
    return {
        "period": decision.period,
        "policy": decision.policy,
        "ticket": decision.ticket,
        "score": decision.score,
        "stake": evaluation.stake,
        "gross_prize": evaluation.gross_prize,
        "net_profit": evaluation.net_profit,
        "hits": hits,
        "hit5_gross": round(float(hit5_gross), 4),
        "features": decision.features.__dict__,
    }


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_policy: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_policy[str(row["policy"])].append(row)
    return {policy: summarize_policy(items) for policy, items in sorted(by_policy.items())}


def summarize_policy(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    stake = sum_float(rows, "stake")
    gross = sum_float(rows, "gross_prize")
    hit5_gross = sum_float(rows, "hit5_gross")
    hits = [int(row["hits"]) for row in rows]
    return {
        "period_count": len(rows),
        "total_stake": round(float(stake), 4),
        "gross_prize": round(float(gross), 4),
        "net_profit": round(float(gross - stake), 4),
        "roi": ratio(gross - stake, stake),
        "roi_without_hit5": ratio(gross - hit5_gross - stake, stake),
        "hit5_gross": round(float(hit5_gross), 4),
        "hit5_periods": sum(value == 5 for value in hits),
        "hit4_periods": sum(value == 4 for value in hits),
        "hit3_periods": sum(value == 3 for value in hits),
        "avg_hits": round(mean(hits), 4) if hits else 0.0,
        "hit_histogram": histogram(hits),
        "profit_period_rate": rate(row["net_profit"] > 0 for row in rows),
        "max_drawdown": max_drawdown(float(row["net_profit"]) for row in rows),
    }


def score_table(summaries: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for policy, summary in sorted(summaries.items()):
        rows.append({"policy": policy, **summary})
    return sorted(rows, key=lambda row: (row["roi_without_hit5"], row["hit4_periods"], row["roi"]), reverse=True)


def common_periods(events_by_name: Mapping[str, Sequence[RankingEvent]], models: Sequence[str]) -> tuple[str, ...]:
    sets = [{event.period for event in events_by_name[name]} for name in models]
    return tuple(sorted(set.intersection(*sets), key=int)) if sets else ()


def event_index(events_by_name: Mapping[str, Sequence[RankingEvent]]) -> dict[tuple[str, str], RankingEvent]:
    return {(model, event.period): event for model, rows in events_by_name.items() for event in rows}


def actual_index(events_by_name: Mapping[str, Sequence[RankingEvent]], model: str) -> dict[str, frozenset[int]]:
    return {event.period: event.actual for event in events_by_name[model]}


def recent_decisions(decisions, window: int | None) -> list:
    if not window:
        return list(decisions)
    periods = sorted({decision.period for decision in decisions}, key=int)[-window:]
    keep = set(periods)
    return [decision for decision in decisions if decision.period in keep]


def current_payload(decision, multiplier: int) -> dict[str, Any]:
    return {
        "policy": decision.policy,
        "ticket": list(decision.ticket),
        "score": decision.score,
        "stake": round(float(BASE_STAKE * int(multiplier)), 4),
        "features": decision.features.__dict__,
    }
