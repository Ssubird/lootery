"""Multi-play ticket policies for Keno8 ranked-number outputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from statistics import mean
from typing import Any, Mapping, Sequence

from co_data_mingpan.evaluation.common import histogram, max_drawdown_from_returns, rate, ratio, sum_float
from co_data_mingpan.evaluation.roi import (
    BASE_STAKE,
    PAYOUT_TABLES,
    PLAY_SIZE,
    evaluate_tickets,
    expand_dantuo,
    hit_count,
    normalize_play,
    normalize_ticket,
    random_expected_value,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent, recent_events

KIND_SINGLE_POSITIONS = "single_positions"
KIND_FUSHI_FRONT_POOL = "fushi_front_pool"
KIND_DANTUO_FRONT = "dantuo_front"
SUPPORTED_KINDS = frozenset({KIND_SINGLE_POSITIONS, KIND_FUSHI_FRONT_POOL, KIND_DANTUO_FRONT})
DEFAULT_MULTIPLIER = 5
NO_TOP_PRIZE_HITS = 0


@dataclass(frozen=True)
class MultiPlayStrategy:
    name: str
    play: str
    kind: str
    ranking_name: str = "gpt_data"
    positions: tuple[int, ...] = ()
    pool_size: int = 0
    dan_count: int = 0
    tuo_count: int = 0

    @property
    def play_size(self) -> int:
        return PLAY_SIZE[normalize_play(self.play)]


def default_multi_play_strategies() -> tuple[MultiPlayStrategy, ...]:
    return (
        MultiPlayStrategy("xuan3_top3_gpt_data", "xuan3", KIND_SINGLE_POSITIONS, positions=(0, 1, 2)),
        MultiPlayStrategy("xuan4_top4_gpt_data", "xuan4", KIND_SINGLE_POSITIONS, positions=(0, 1, 2, 3)),
        MultiPlayStrategy("xuan5_top5_gpt_data", "xuan5", KIND_SINGLE_POSITIONS, positions=(0, 1, 2, 3, 4)),
        MultiPlayStrategy("xuan3_spread_gpt_data", "xuan3", KIND_SINGLE_POSITIONS, positions=(0, 1, 4)),
        MultiPlayStrategy("xuan4_spread_gpt_data", "xuan4", KIND_SINGLE_POSITIONS, positions=(0, 1, 4, 7)),
        MultiPlayStrategy("xuan5_spread_gpt_data", "xuan5", KIND_SINGLE_POSITIONS, positions=(0, 1, 4, 7, 11)),
        MultiPlayStrategy("xuan3_pool5_fushi", "xuan3", KIND_FUSHI_FRONT_POOL, pool_size=5),
        MultiPlayStrategy("xuan4_pool6_fushi", "xuan4", KIND_FUSHI_FRONT_POOL, pool_size=6),
        MultiPlayStrategy("xuan5_pool7_fushi", "xuan5", KIND_FUSHI_FRONT_POOL, pool_size=7),
        MultiPlayStrategy("xuan3_dantuo_1_4", "xuan3", KIND_DANTUO_FRONT, dan_count=1, tuo_count=4),
        MultiPlayStrategy("xuan4_dantuo_2_5", "xuan4", KIND_DANTUO_FRONT, dan_count=2, tuo_count=5),
        MultiPlayStrategy("xuan5_dantuo_2_6", "xuan5", KIND_DANTUO_FRONT, dan_count=2, tuo_count=6),
        MultiPlayStrategy(
            "xuan5_top5_gpt_data_residual",
            "xuan5",
            KIND_SINGLE_POSITIONS,
            ranking_name="gpt_data_residual",
            positions=(0, 1, 2, 3, 4),
        ),
        MultiPlayStrategy(
            "xuan5_spread_gpt_data_residual",
            "xuan5",
            KIND_SINGLE_POSITIONS,
            ranking_name="gpt_data_residual",
            positions=(0, 1, 4, 7, 11),
        ),
    )


def build_strategy_tickets(strategy: MultiPlayStrategy, ranked: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    validate_strategy(strategy)
    ranking = normalize_ranking(ranked)
    if strategy.kind == KIND_SINGLE_POSITIONS:
        return (ticket_from_positions(ranking, strategy.positions, strategy.play_size),)
    if strategy.kind == KIND_FUSHI_FRONT_POOL:
        return fushi_tickets(ranking, strategy.play, strategy.pool_size)
    if strategy.kind == KIND_DANTUO_FRONT:
        return dantuo_tickets(ranking, strategy)
    raise ValueError(f"unsupported strategy kind: {strategy.kind}")


def evaluate_multi_play(
    events: Sequence[RankingEvent],
    strategies: Sequence[MultiPlayStrategy],
    *,
    multiplier: int = DEFAULT_MULTIPLIER,
    window: int | None = None,
) -> dict[str, Any]:
    scoped = recent_events(events, window)
    rows = period_results(scoped, strategies, multiplier=multiplier)
    summaries = summarize_period_results(rows)
    return {
        "window": window,
        "period_count": len(sorted({event.period for event in scoped})),
        "multiplier": int(multiplier),
        "summary": summaries,
        "score_table": score_table(summaries),
    }


def current_strategy_plans(
    current_by_name: Mapping[str, Sequence[int]],
    strategies: Sequence[MultiPlayStrategy],
    *,
    multiplier: int = DEFAULT_MULTIPLIER,
) -> list[dict[str, Any]]:
    plans = []
    for strategy in strategies:
        ranked = current_by_name.get(strategy.ranking_name)
        if ranked is None:
            raise KeyError(f"missing current ranking for {strategy.ranking_name}")
        tickets = build_strategy_tickets(strategy, ranked)
        plans.append(plan_payload(strategy, tickets, multiplier))
    return plans


def random_ev_by_play(multiplier: int = DEFAULT_MULTIPLIER) -> dict[str, dict[str, Any]]:
    return {
        play: random_expected_value(play, multiplier=multiplier)
        for play in ("xuan3", "xuan4", "xuan5")
    }


def validate_strategy(strategy: MultiPlayStrategy) -> None:
    normalize_play(strategy.play)
    if strategy.kind not in SUPPORTED_KINDS:
        raise ValueError(f"unsupported strategy kind: {strategy.kind}")
    if strategy.kind == KIND_SINGLE_POSITIONS and len(strategy.positions) != strategy.play_size:
        raise ValueError(f"{strategy.name} needs {strategy.play_size} positions")
    if strategy.kind == KIND_FUSHI_FRONT_POOL and strategy.pool_size < strategy.play_size:
        raise ValueError(f"{strategy.name} pool_size must be >= play size")
    if strategy.kind == KIND_DANTUO_FRONT:
        validate_dantuo_strategy(strategy)


def validate_dantuo_strategy(strategy: MultiPlayStrategy) -> None:
    if strategy.dan_count <= 0:
        raise ValueError(f"{strategy.name} dan_count must be positive")
    if strategy.dan_count >= strategy.play_size:
        raise ValueError(f"{strategy.name} dan_count must be smaller than play size")
    if strategy.tuo_count < strategy.play_size - strategy.dan_count:
        raise ValueError(f"{strategy.name} tuo_count is too small")


def normalize_ranking(ranked: Sequence[int]) -> tuple[int, ...]:
    values = normalize_ticket(ranked)
    if len(values) != len(tuple(ranked)):
        raise ValueError("ranked numbers contain duplicates")
    return tuple(int(value) for value in ranked)


def ticket_from_positions(ranking: Sequence[int], positions: Sequence[int], size: int) -> tuple[int, ...]:
    if max(positions, default=-1) >= len(ranking):
        raise ValueError("ranking is shorter than requested positions")
    ticket = tuple(int(ranking[index]) for index in positions)
    normalized = normalize_ticket(ticket)
    if len(normalized) != size:
        raise ValueError(f"positions produced {len(normalized)} unique numbers, expected {size}")
    return normalized


def fushi_tickets(ranking: Sequence[int], play: str, pool_size: int) -> tuple[tuple[int, ...], ...]:
    play = normalize_play(play)
    if len(ranking) < pool_size:
        raise ValueError("ranking is shorter than fushi pool_size")
    pool = normalize_ticket(ranking[:pool_size])
    return tuple(tuple(combo) for combo in combinations(pool, PLAY_SIZE[play]))


def dantuo_tickets(ranking: Sequence[int], strategy: MultiPlayStrategy) -> tuple[tuple[int, ...], ...]:
    end = strategy.dan_count + strategy.tuo_count
    if len(ranking) < end:
        raise ValueError("ranking is shorter than dantuo front width")
    dan = ranking[: strategy.dan_count]
    tuo = ranking[strategy.dan_count : end]
    return expand_dantuo(dan, tuo, play=strategy.play)


def period_results(
    events: Sequence[RankingEvent],
    strategies: Sequence[MultiPlayStrategy],
    *,
    multiplier: int,
) -> list[dict[str, Any]]:
    by_model = defaultdict(list)
    for event in events:
        by_model[event.model].append(event)
    rows: list[dict[str, Any]] = []
    for strategy in strategies:
        if strategy.ranking_name not in by_model:
            raise KeyError(f"missing ranking events for {strategy.ranking_name}")
        for event in sorted(by_model[strategy.ranking_name], key=lambda row: int(row.period)):
            rows.append(evaluate_strategy_period(strategy, event, multiplier))
    return rows


def evaluate_strategy_period(
    strategy: MultiPlayStrategy,
    event: RankingEvent,
    multiplier: int,
) -> dict[str, Any]:
    tickets = build_strategy_tickets(strategy, event.ranked)
    evaluation = evaluate_tickets(tickets, event.actual, play=strategy.play, multiplier=multiplier)
    hits = [hit_count(ticket, event.actual) for ticket in tickets]
    top_hit = strategy.play_size
    top_count = int(evaluation.hit_histogram.get(top_hit, NO_TOP_PRIZE_HITS))
    top_gross = top_count * PAYOUT_TABLES[normalize_play(strategy.play)].get(top_hit, 0.0) * int(multiplier)
    return {
        "period": event.period,
        "strategy": strategy.name,
        "play": normalize_play(strategy.play),
        "kind": strategy.kind,
        "ranking_name": strategy.ranking_name,
        "ticket_count": evaluation.bet_count,
        "stake": evaluation.stake,
        "gross_prize": evaluation.gross_prize,
        "net_profit": evaluation.net_profit,
        "best_hits": max(hits) if hits else 0,
        "top_prize_tickets": top_count,
        "top_prize_gross": round(float(top_gross), 4),
        "hit_histogram": dict(evaluation.hit_histogram),
    }


def summarize_period_results(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_strategy: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_strategy[str(row["strategy"])].append(row)
    return {name: summarize_strategy(rows) for name, rows in sorted(by_strategy.items())}


def summarize_strategy(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total_stake = sum_float(rows, "stake")
    gross = sum_float(rows, "gross_prize")
    top_gross = sum_float(rows, "top_prize_gross")
    net = gross - total_stake
    net_without_top = gross - top_gross - total_stake
    best_hits = [int(row["best_hits"]) for row in rows]
    return {
        "period_count": len(rows),
        "play": rows[0]["play"],
        "kind": rows[0]["kind"],
        "ranking_name": rows[0]["ranking_name"],
        "total_tickets": sum(int(row["ticket_count"]) for row in rows),
        "total_stake": round(float(total_stake), 4),
        "gross_prize": round(float(gross), 4),
        "net_profit": round(float(net), 4),
        "roi": ratio(net, total_stake),
        "roi_without_top_prize": ratio(net_without_top, total_stake),
        "top_prize_gross": round(float(top_gross), 4),
        "top_prize_periods": sum(int(row["top_prize_tickets"] > 0) for row in rows),
        "profit_period_rate": rate(row["net_profit"] > 0 for row in rows),
        "prize_period_rate": rate(row["gross_prize"] > 0 for row in rows),
        "avg_best_hits": round(mean(best_hits), 4) if best_hits else 0.0,
        "best_hit_histogram": histogram(best_hits),
        "ticket_hit_histogram": aggregate_hit_histogram(rows),
        "max_drawdown": max_drawdown_from_returns(float(row["net_profit"]) for row in rows),
    }


def score_table(summaries: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for name, summary in sorted(summaries.items()):
        rows.append(
            {
                "strategy": name,
                "play": summary["play"],
                "kind": summary["kind"],
                "ranking_name": summary["ranking_name"],
                "roi": summary["roi"],
                "roi_without_top_prize": summary["roi_without_top_prize"],
                "net_profit": summary["net_profit"],
                "total_stake": summary["total_stake"],
                "max_drawdown": summary["max_drawdown"],
                "top_prize_periods": summary["top_prize_periods"],
                "avg_best_hits": summary["avg_best_hits"],
            }
        )
    return sorted(rows, key=score_sort_key, reverse=True)


def score_sort_key(row: Mapping[str, Any]) -> tuple[float, float, float]:
    return (
        float(row["roi_without_top_prize"]),
        float(row["roi"]),
        -float(row["max_drawdown"]),
    )


def plan_payload(strategy: MultiPlayStrategy, tickets: Sequence[Sequence[int]], multiplier: int) -> dict[str, Any]:
    return {
        "strategy": strategy.name,
        "play": normalize_play(strategy.play),
        "kind": strategy.kind,
        "ranking_name": strategy.ranking_name,
        "multiplier": int(multiplier),
        "ticket_count": len(tickets),
        "stake": round(float(len(tickets) * BASE_STAKE * int(multiplier)), 4),
        "tickets": [list(ticket) for ticket in tickets],
    }


def aggregate_hit_histogram(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: Counter[int] = Counter()
    for row in rows:
        for hits, count in dict(row["hit_histogram"]).items():
            counts[int(hits)] += int(count)
    return {str(key): counts[key] for key in sorted(counts)}
