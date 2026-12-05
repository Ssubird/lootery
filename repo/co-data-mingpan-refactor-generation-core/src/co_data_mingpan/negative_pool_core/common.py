"""Core builders and metrics for Stage60."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Mapping, Sequence

from co_data_mingpan.evaluation.roi import BASE_STAKE, PAYOUT_TABLES, evaluate_tickets, expand_dantuo, hit_count

from co_data_mingpan.optimization.cover_design import greedy_cover_tickets

NUMBER_UNIVERSE = tuple(range(1, 81))
ZONES = ((1, 20), (21, 40), (41, 60), (61, 80))
TRAIN_FRACTION = 0.5
BIG_POOL_SIZE = 40
PORTFOLIO_SIZES = (3, 5)
MAX_PAIRWISE_JACCARD = 0.6


@dataclass(frozen=True)
class Stage60Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class SupportState:
    positive: tuple[int, ...]
    anti: tuple[int, ...]
    support: Mapping[int, float]
    count: Mapping[int, int]


@dataclass(frozen=True)
class Record:
    period: str
    actual: frozenset[int]
    top_k: tuple[Mapping[str, Any], ...]
    state: SupportState


@dataclass(frozen=True)
class Plan:
    name: str
    family: str
    ranking: tuple[int, ...]
    big_pool: tuple[int, ...]
    negative_pool: tuple[int, ...]


@dataclass(frozen=True)
class PlanVariant:
    name: str
    family: str
    build: Callable[[SupportState], Plan]


@dataclass(frozen=True)
class BuyStrategy:
    name: str
    play: str
    form: str
    build: Callable[[Plan], list[tuple[int, ...]]]


def support_state(top_k: Sequence[Mapping[str, Any]]) -> SupportState:
    support = {number: 0.0 for number in NUMBER_UNIVERSE}
    count = {number: 0 for number in NUMBER_UNIVERSE}
    total = max(1, len(top_k))
    for index, entry in enumerate(top_k):
        weight = entry_weight(entry, index=index, total=total)
        for value in entry.get("ticket") or []:
            number = int(value)
            support[number] = support.get(number, 0.0) + weight
            count[number] = count.get(number, 0) + 1
    positive = tuple(sorted(NUMBER_UNIVERSE, key=lambda n: (-support[n], -count[n], n)))
    anti = tuple(sorted(NUMBER_UNIVERSE, key=lambda n: (support[n], count[n], n)))
    return SupportState(positive=positive, anti=anti, support=support, count=count)


def entry_weight(entry: Mapping[str, Any], *, index: int, total: int) -> float:
    score = float(entry.get("score") or entry.get("verifier_score") or 0.0)
    if score > 0:
        return score
    return (total - index) / total


def plan_variants() -> list[PlanVariant]:
    return [
        PlanVariant("baseline_positive", "baseline", baseline_plan),
        PlanVariant(
            "global_neg20",
            "global_negative_space",
            lambda state: negative_plan(state=state, name="global_neg20", mode="global", per_zone=5),
        ),
        PlanVariant(
            "inside_big_neg12",
            "inside_big_pool_negative",
            lambda state: negative_plan(state=state, name="inside_big_neg12", mode="inside_big", per_zone=3),
        ),
        PlanVariant(
            "inside_big_neg20",
            "inside_big_pool_negative",
            lambda state: negative_plan(state=state, name="inside_big_neg20", mode="inside_big", per_zone=5),
        ),
    ]


def baseline_plan(state: SupportState) -> Plan:
    ranking = complete_ranking(state.positive)
    return Plan(
        name="baseline_positive",
        family="baseline",
        ranking=ranking,
        big_pool=ranking[:BIG_POOL_SIZE],
        negative_pool=(),
    )


def negative_plan(*, state: SupportState, name: str, mode: str, per_zone: int) -> Plan:
    seed_pool = state.positive[:BIG_POOL_SIZE]
    if mode == "global":
        negative = balanced_low(state.anti, per_zone=per_zone)
    elif mode == "inside_big":
        negative = inside_big_negative(seed_pool=seed_pool, state=state, per_zone=per_zone)
    else:
        raise ValueError(f"unsupported negative mode: {mode}")
    ranking = complete_ranking(tuple(n for n in state.positive if n not in set(negative)) + negative)
    return Plan(name=name, family=mode, ranking=ranking, big_pool=ranking[:BIG_POOL_SIZE], negative_pool=negative)


def balanced_low(ranking: Sequence[int], *, per_zone: int) -> tuple[int, ...]:
    values: list[int] = []
    for low, high in ZONES:
        zone_values = [number for number in ranking if low <= number <= high]
        values.extend(zone_values[:per_zone])
    return tuple(values)


def inside_big_negative(*, seed_pool: Sequence[int], state: SupportState, per_zone: int) -> tuple[int, ...]:
    values: list[int] = []
    seed = set(seed_pool)
    for low, high in ZONES:
        zone_values = [number for number in seed if low <= number <= high]
        ordered = sorted(zone_values, key=lambda n: (state.support[n], state.count[n], -rank_index(seed_pool, n)))
        values.extend(ordered[:per_zone])
    return tuple(values)


def rank_index(ranking: Sequence[int], number: int) -> int:
    try:
        return ranking.index(number)
    except ValueError:
        return len(ranking)


def complete_ranking(ranking: Sequence[int]) -> tuple[int, ...]:
    seen: set[int] = set()
    values: list[int] = []
    for number in ranking:
        value = int(number)
        if value not in seen:
            values.append(value)
            seen.add(value)
    values.extend(number for number in NUMBER_UNIVERSE if number not in seen)
    return tuple(values)


def buy_strategies() -> list[BuyStrategy]:
    return [
        BuyStrategy("xuan5_single_top5", "xuan5", "single", lambda plan: [tuple(plan.ranking[:5])]),
        BuyStrategy("xuan5_fushi_top10", "xuan5", "fushi", lambda plan: fushi(plan.ranking[:10], k=5)),
        BuyStrategy("xuan5_wheel10_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:10], k=5, t=4)),
        BuyStrategy("xuan5_dantuo_2dan8tuo", "xuan5", "dantuo", lambda plan: list(expand_dantuo(plan.ranking[:2], plan.ranking[2:10], play="xuan5"))),
        BuyStrategy("xuan5_dan_wheel_2dan8tuo_bao2", "xuan5", "dan_wheel", dan_wheel_2dan8tuo),
        BuyStrategy("xuan5_chunk8_top40", "xuan5", "multi_single", lambda plan: chunk_tickets(plan.big_pool, width=5, chunks=8)),
        BuyStrategy("xuan6_fushi_top8", "xuan6", "fushi", lambda plan: fushi(plan.ranking[:8], k=6)),
        BuyStrategy("xuan7_fushi_top10", "xuan7", "fushi", lambda plan: fushi(plan.ranking[:10], k=7)),
    ]


def fushi(pool: Sequence[int], *, k: int) -> list[tuple[int, ...]]:
    return [tuple(combo) for combo in combinations(tuple(int(number) for number in pool), k)]


def dan_wheel_2dan8tuo(plan: Plan) -> list[tuple[int, ...]]:
    dan = tuple(plan.ranking[:2])
    tuo_pool = tuple(plan.ranking[2:10])
    return [tuple(sorted((*dan, *ticket))) for ticket in greedy_cover_tickets(tuo_pool, k=3, t=2)]


def chunk_tickets(pool: Sequence[int], *, width: int, chunks: int) -> list[tuple[int, ...]]:
    values = tuple(int(number) for number in pool[: width * chunks])
    return [tuple(values[index : index + width]) for index in range(0, len(values), width) if len(values[index : index + width]) == width]


def ticket_eval(*, tickets: Sequence[Sequence[int]], actual: frozenset[int], play: str) -> dict[str, Any]:
    result = evaluate_tickets(tickets, actual, play=play)
    best_hits = max((hit_count(ticket, actual) for ticket in tickets), default=0)
    top_hits = int(play.replace("xuan", ""))
    top_prize_gross = sum(
        PAYOUT_TABLES[play].get(top_hits, 0.0)
        for ticket in tickets
        if hit_count(ticket, actual) == top_hits
    )
    return {
        "ticket_count": int(result.bet_count),
        "stake": float(result.stake),
        "gross_prize": float(result.gross_prize),
        "net_profit": float(result.net_profit),
        "net_without_top_prize": float(result.gross_prize - top_prize_gross - result.stake),
        "best_hits": best_hits,
        "hit4plus": int(best_hits >= 4),
        "hit5plus": int(best_hits >= 5),
    }


def bet_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    stake = sum(float(row["stake"]) for row in rows)
    net = sum(float(row["net_profit"]) for row in rows)
    net_no_top = sum(float(row["net_without_top_prize"]) for row in rows)
    return {
        "period_count": len(rows),
        "ticket_count_avg": round(mean_value([row["ticket_count"] for row in rows]), 4),
        "stake": round(stake, 4),
        "net_profit": round(net, 4),
        "roi": round(net / stake, 6) if stake else 0.0,
        "net_without_top_prize": round(net_no_top, 4),
        "roi_without_top_prize": round(net_no_top / stake, 6) if stake else 0.0,
        "avg_best_hits": round(mean_value([row["best_hits"] for row in rows]), 6),
        "hit4plus_count": sum(int(row["hit4plus"]) for row in rows),
        "hit4plus_rate": round(mean_value([row["hit4plus"] for row in rows]), 6),
        "hit5plus_count": sum(int(row["hit5plus"]) for row in rows),
    }


def top_rows(rows: Mapping[str, Sequence[Mapping[str, Any]]], *, metric: str) -> list[dict[str, Any]]:
    summaries = [{"key": key, **bet_summary(value)} for key, value in rows.items()]
    return sorted(summaries, key=lambda row: (-float(row[metric]), -float(row["avg_best_hits"]), row["key"]))[:20]


def pool_hits(pool: Sequence[int], actual: frozenset[int]) -> int:
    return len(set(int(number) for number in pool) & set(actual))


def hit_summary(hits: Sequence[int]) -> dict[str, Any]:
    return {
        "period_count": len(hits),
        "avg_hits": round(mean_value(hits), 6),
        "ge4": sum(hit >= 4 for hit in hits),
        "ge5": sum(hit >= 5 for hit in hits),
        "ge6": sum(hit >= 6 for hit in hits),
        "min": min(hits) if hits else 0,
        "max": max(hits) if hits else 0,
    }


def delta(left_hits: Sequence[int], right_hits: Sequence[int]) -> dict[str, Any]:
    diffs = [int(left) - int(right) for left, right in zip(left_hits, right_hits)]
    return {
        "mean_diff": round(mean_value(diffs), 6),
        "left_better": sum(diff > 0 for diff in diffs),
        "equal": sum(diff == 0 for diff in diffs),
        "right_better": sum(diff < 0 for diff in diffs),
    }


def mean_value(values: Sequence[Any]) -> float:
    return mean([float(value) for value in values]) if values else 0.0


def ticket_support(ticket: Sequence[int], state: SupportState) -> float:
    return sum(float(state.support.get(int(number), 0.0)) for number in ticket)


def ticket_tuple(ticket: Sequence[int]) -> tuple[int, ...]:
    return tuple(sorted(set(int(number) for number in ticket)))


def jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    left, right = set(a), set(b)
    return len(left & right) / len(left | right)
