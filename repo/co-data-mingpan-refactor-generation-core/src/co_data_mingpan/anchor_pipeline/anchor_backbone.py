"""Anchor-first ranking transforms shared by source-anchor pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

NUMBER_UNIVERSE = tuple(range(1, 81))
TICKET_SIZE = 5
ROOT_KEEP_FROM_SOURCE_TICKET = 3
COLD_LOOKBACK = 50
RECENT_SHORT = 10
RECENT_LONG = 30

PROFILE_WEIGHTS = {
    "root_anchor_blend": {
        "source": 0.44,
        "band_short": 0.20,
        "band_long": 0.10,
        "cold50": 0.12,
        "prev_band": 0.10,
        "prev_neighbor_only": 0.04,
    },
    "root_anchor_cold50": {
        "source": 0.34,
        "band_short": 0.15,
        "band_long": 0.06,
        "cold50": 0.30,
        "prev_band": 0.03,
        "prev_neighbor_only": 0.12,
    },
    "root_anchor_neighbor": {
        "source": 0.36,
        "band_short": 0.15,
        "band_long": 0.05,
        "cold50": 0.07,
        "prev_band": 0.12,
        "prev_neighbor_only": 0.25,
    },
}
ROOT_VARIANTS = frozenset(PROFILE_WEIGHTS)


@dataclass(frozen=True)
class AnchorContext:
    actual_by_period: Mapping[str, set[int]]
    period_order: Sequence[str]
    factors_by_period: Mapping[str, Mapping[int, Mapping[str, float]]] | None = None


def anchorized_ticket(
    context: AnchorContext,
    *,
    period: str,
    variant: str,
    ticket: Sequence[int],
) -> list[int]:
    ranking = anchorized_ranking(context, period=period, variant=variant, ranking=ticket)
    source = complete_ranking(ticket)
    rank_map = {number: index for index, number in enumerate(ranking)}
    keep = sorted(source[:TICKET_SIZE], key=lambda number: rank_map[number])[:ROOT_KEEP_FROM_SOURCE_TICKET]
    output = list(keep)
    for number in ranking:
        if number not in output:
            output.append(number)
        if len(output) >= TICKET_SIZE:
            break
    return sorted(output[:TICKET_SIZE])


def anchorized_ranking(
    context: AnchorContext,
    *,
    period: str,
    variant: str,
    ranking: Sequence[int],
) -> list[int]:
    if variant not in ROOT_VARIANTS:
        return complete_ranking(ranking)
    source = complete_ranking(ranking)
    source_rank = {number: index for index, number in enumerate(source)}
    factors = anchor_factors(context, period)
    weights = PROFILE_WEIGHTS[variant]
    return sorted(
        source,
        key=lambda number: (-anchor_score(number, source_rank=source_rank, factors=factors, weights=weights), source_rank[number], number),
    )


def anchor_score(
    number: int,
    *,
    source_rank: Mapping[int, int],
    factors: Mapping[int, Mapping[str, float]],
    weights: Mapping[str, float],
) -> float:
    source_value = 1.0 - (float(source_rank[number]) / float(len(NUMBER_UNIVERSE) - 1))
    data = factors[number]
    return (
        weights["source"] * source_value
        + weights["band_short"] * data["band_short"]
        + weights["band_long"] * data["band_long"]
        + weights["cold50"] * data["cold50"]
        + weights["prev_band"] * data["prev_band"]
        + weights["prev_neighbor_only"] * data["prev_neighbor_only"]
    )


def anchor_factors(context: AnchorContext, period: str) -> dict[int, dict[str, float]]:
    cached = None if context.factors_by_period is None else context.factors_by_period.get(str(period))
    if cached is not None:
        return {int(number): dict(values) for number, values in cached.items()}
    return compute_anchor_factors(context.actual_by_period, context.period_order, period)


def precompute_anchor_factors(
    actual_by_period: Mapping[str, set[int]],
    period_order: Sequence[str],
) -> dict[str, dict[int, dict[str, float]]]:
    return {
        str(period): compute_anchor_factors(actual_by_period, period_order, str(period))
        for period in period_order
    }


def compute_anchor_factors(
    actual_by_period: Mapping[str, set[int]],
    period_order: Sequence[str],
    period: str,
) -> dict[int, dict[str, float]]:
    prior = [actual_by_period[p] for p in period_order if int(p) < int(period)]
    recent_short = prior[-RECENT_SHORT:]
    recent_long = prior[-RECENT_LONG:]
    previous = prior[-1] if prior else set()
    return {
        number: {
            "band_short": band_frequency(number, recent_short),
            "band_long": band_frequency(number, recent_long),
            "cold50": cold_score(number, prior[-COLD_LOOKBACK:]),
            "prev_band": 1.0 if set(neighbor_band(number)) & previous else 0.0,
            "prev_neighbor_only": previous_neighbor_only(number, previous),
        }
        for number in NUMBER_UNIVERSE
    }


def band_frequency(number: int, draws: Sequence[set[int]]) -> float:
    if not draws:
        return 0.0
    band = set(neighbor_band(number))
    return sum(1 for draw in draws if band & draw) / float(len(draws))


def cold_score(number: int, draws: Sequence[set[int]]) -> float:
    for age, draw in enumerate(reversed(draws), start=1):
        if number in draw:
            return min(float(age), float(COLD_LOOKBACK)) / float(COLD_LOOKBACK)
    return 1.0


def previous_neighbor_only(number: int, previous: set[int]) -> float:
    if number in previous:
        return 0.0
    neighbors = {candidate for candidate in (number - 1, number + 1) if candidate in NUMBER_UNIVERSE}
    return 1.0 if neighbors & previous else 0.0


def neighbor_band(number: int) -> tuple[int, ...]:
    return tuple(candidate for candidate in (number - 1, number, number + 1) if candidate in NUMBER_UNIVERSE)


def complete_ranking(values: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    output: list[int] = []
    for raw in values:
        number = int(raw)
        if number in NUMBER_UNIVERSE and number not in seen:
            output.append(number)
            seen.add(number)
    for number in NUMBER_UNIVERSE:
        if number not in seen:
            output.append(number)
    return output
