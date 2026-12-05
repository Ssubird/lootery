"""Expanded xuan5 candidate pool construction for verifier experiments."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import random
from typing import Iterable, Mapping, Sequence

from co_data_mingpan.evaluation.ticket_pattern_mining import CoOccurrenceTables, UNIVERSE

TICKET_SIZE = 5


@dataclass(frozen=True)
class CandidatePoolConfig:
    # The former baseline layer (target-period policy tickets) and top_prob layer
    # (upstream base ranking) are gone: both could only be built from inputs that
    # do not exist for an unsettled period and were therefore fabricated at serve
    # time. residual_aug absorbs top_prob's budget because protected_augmented is
    # the same base ranking with a residual-reordered tail — the two layers sampled
    # from near-identical number pools.
    target_size: int = 90
    layer_residual_aug: int = 40
    layer_source_gate: int = 15
    layer_cadence: int = 10
    layer_pair_lift: int = 20
    layer_hub_anchored: int = 10
    sampling_seed_base: int = 0
    cadence_lookback: int = 60


@dataclass(frozen=True)
class CandidateTicket:
    ticket: tuple[int, ...]
    source_layer: str
    sampling_weight: float


def build_period_candidate_pool(
    *,
    period: str,
    residual_aug_top20: Sequence[int],
    source_gate_top20: Sequence[int],
    past_hit4plus_tickets: Sequence[Sequence[int]],
    pattern_tables: CoOccurrenceTables,
    config: CandidatePoolConfig = CandidatePoolConfig(),
    blocked_numbers: Iterable[int] | None = None,
) -> tuple[CandidateTicket, ...]:
    """Build the period's candidates from inputs that exist before the draw.

    Every layer is seeded from a residual-memory slot, settled policy history or
    the co-occurrence tables — all of which the producers emit identically for a
    settled and an unsettled period.
    """
    seed = int(config.sampling_seed_base) + int(period)
    rng = random.Random(seed)
    candidates: dict[tuple[int, ...], CandidateTicket] = {}
    add_sampled_layer(candidates, "residual_aug", residual_aug_top20, config.layer_residual_aug, rng)
    add_sampled_layer(candidates, "source_gate", source_gate_top20, config.layer_source_gate, rng)
    add_cadence_layer(candidates, past_hit4plus_tickets, config.layer_cadence)
    add_pair_lift_layer(candidates, pattern_tables, config.layer_pair_lift, rng)
    add_hub_anchored_layer(candidates, pattern_tables, residual_aug_top20, config.layer_hub_anchored, rng)
    return filter_blocked(tuple(candidates.values()), blocked_numbers)


def filter_blocked(
    candidates: Sequence[CandidateTicket],
    blocked_numbers: Iterable[int] | None,
) -> tuple[CandidateTicket, ...]:
    if not blocked_numbers:
        return tuple(candidates)
    blocked = {int(number) for number in blocked_numbers}
    return tuple(item for item in candidates if blocked.isdisjoint(item.ticket))


def add_sampled_layer(
    candidates: dict[tuple[int, ...], CandidateTicket],
    layer: str,
    ranking: Sequence[int],
    count: int,
    rng: random.Random,
) -> None:
    pool = tuple(unique_valid(ranking)[:20])
    if len(pool) < TICKET_SIZE:
        return
    weights = rank_weights(pool)
    for _ in range(int(count)):
        ticket = weighted_ticket(pool, weights, rng)
        add_candidate(candidates, ticket, layer, ticket_weight(ticket, weights))


def add_cadence_layer(
    candidates: dict[tuple[int, ...], CandidateTicket],
    past_hit4plus_tickets: Sequence[Sequence[int]],
    count: int,
) -> None:
    seen: dict[tuple[int, ...], int] = {}
    for ticket in past_hit4plus_tickets:
        normalized = normalize_ticket(ticket)
        seen[normalized] = seen.get(normalized, 0) + 1
    ranked = sorted(seen.items(), key=lambda item: (-item[1], item[0]))
    for ticket, weight in ranked[: int(count)]:
        add_candidate(candidates, ticket, "cadence", float(weight))


def add_pair_lift_layer(
    candidates: dict[tuple[int, ...], CandidateTicket],
    tables: CoOccurrenceTables,
    count: int,
    rng: random.Random,
) -> None:
    numbers = tuple(range(1, UNIVERSE + 1))
    weights = [max(1.0, float(tables.hub_score.get(number, 0))) for number in numbers]
    attempts = 0
    added = 0
    while added < int(count) and attempts < int(count) * 80:
        attempts += 1
        ticket = tuple(sorted(rng.choices(numbers, weights=weights, k=TICKET_SIZE)))
        if len(set(ticket)) != TICKET_SIZE:
            continue
        if strong_pair_count(ticket, tables, threshold=1.10) < 2:
            continue
        add_candidate(candidates, ticket, "pair_lift", pair_lift_sum(ticket, tables))
        added += 1


def add_hub_anchored_layer(
    candidates: dict[tuple[int, ...], CandidateTicket],
    tables: CoOccurrenceTables,
    ranking: Sequence[int],
    count: int,
    rng: random.Random,
) -> None:
    hubs = [number for number, _ in sorted(tables.hub_score.items(), key=lambda item: (-item[1], item[0]))[:5]]
    pool = tuple(unique_valid(ranking)[:20])
    if not hubs or len(pool) < TICKET_SIZE:
        return
    weights = rank_weights(pool)
    for _ in range(int(count)):
        hub = rng.choice(hubs)
        rest_pool = tuple(number for number in pool if number != hub)
        rest_weights = [weights[number] for number in rest_pool]
        rest = weighted_unique(rest_pool, rest_weights, TICKET_SIZE - 1, rng)
        add_candidate(candidates, tuple(sorted((hub, *rest))), "hub_anchored", float(tables.hub_score.get(hub, 0)))


def add_candidate(
    candidates: dict[tuple[int, ...], CandidateTicket],
    ticket: tuple[int, ...],
    source_layer: str,
    sampling_weight: float,
) -> None:
    candidates.setdefault(ticket, CandidateTicket(ticket=ticket, source_layer=source_layer, sampling_weight=float(sampling_weight)))


def normalize_ticket(ticket: Sequence[int]) -> tuple[int, ...]:
    values = tuple(sorted(int(number) for number in ticket))
    if len(values) != TICKET_SIZE or len(set(values)) != TICKET_SIZE:
        raise ValueError(f"ticket must have {TICKET_SIZE} unique numbers: {ticket}")
    if values[0] < 1 or values[-1] > UNIVERSE:
        raise ValueError(f"ticket out of range: {ticket}")
    return values


def unique_valid(ranking: Sequence[int]) -> list[int]:
    seen = set()
    values = []
    for number in ranking:
        value = int(number)
        if 1 <= value <= UNIVERSE and value not in seen:
            values.append(value)
            seen.add(value)
    return values


def rank_weights(pool: Sequence[int]) -> dict[int, float]:
    return {int(number): 1.0 / float(index + 1) for index, number in enumerate(pool)}


def weighted_ticket(pool: Sequence[int], weights: Mapping[int, float], rng: random.Random) -> tuple[int, ...]:
    ordered_weights = [float(weights[number]) for number in pool]
    return tuple(sorted(weighted_unique(tuple(pool), ordered_weights, TICKET_SIZE, rng)))


def weighted_unique(pool: Sequence[int], weights: Sequence[float], count: int, rng: random.Random) -> tuple[int, ...]:
    remaining = list(pool)
    remaining_weights = list(weights)
    chosen = []
    for _ in range(int(count)):
        pick = rng.choices(remaining, weights=remaining_weights, k=1)[0]
        idx = remaining.index(pick)
        chosen.append(int(pick))
        remaining.pop(idx)
        remaining_weights.pop(idx)
    return tuple(chosen)


def ticket_weight(ticket: Sequence[int], weights: Mapping[int, float]) -> float:
    value = 1.0
    for number in ticket:
        value *= float(weights.get(int(number), 0.01))
    return value


def strong_pair_count(ticket: Sequence[int], tables: CoOccurrenceTables, *, threshold: float) -> int:
    return sum(1 for a, b in combinations(ticket, 2) if tables.pair_lift(a, b) > float(threshold))


def pair_lift_sum(ticket: Sequence[int], tables: CoOccurrenceTables) -> float:
    return sum(tables.pair_lift(a, b) for a, b in combinations(ticket, 2))
