"""Selector zoo for Stage147 temporal stress tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

POOL_SIZE = 12
MAX_NUMBER = 80
MIN_NUMBER = 1
HALF_SPLIT = 2
NEIGHBOR_OFFSETS = (-20, -10, -2, -1, 1, 2, 10, 20)
ZONE_QUOTAS_4422 = ((1, 20, 4), (21, 40, 4), (41, 60, 2), (61, 80, 2))
ZONE_QUOTAS_3333 = ((1, 20, 3), (21, 40, 3), (41, 60, 3), (61, 80, 3))


class PeriodLike(Protocol):
    period: str
    previous: frozenset[int]
    prev_previous: frozenset[int]
    fusion_pool12: tuple[int, ...]
    residual_pool12: tuple[int, ...]


@dataclass(frozen=True)
class SelectorSpec:
    name: str
    choose: Callable[[PeriodLike], tuple[int, ...]]


def selector_zoo() -> list[SelectorSpec]:
    return [
        SelectorSpec("low12", lambda case: lowest_numbers(case, POOL_SIZE)),
        SelectorSpec("high12", lambda case: highest_numbers(case, POOL_SIZE)),
        SelectorSpec("source_rank12", lambda case: ranked_numbers(case, POOL_SIZE)),
        SelectorSpec("intersection_first12", lambda case: intersection_first(case, POOL_SIZE)),
        SelectorSpec("low_intersection12", lambda case: low_intersection(case, POOL_SIZE)),
        SelectorSpec("prev_overlap12", lambda case: previous_first(case, POOL_SIZE)),
        SelectorSpec("anti_prev12", lambda case: anti_previous_first(case, POOL_SIZE)),
        SelectorSpec("recent2_hot12", lambda case: recent2_first(case, POOL_SIZE)),
        SelectorSpec("recent2_cold12", lambda case: recent2_cold_first(case, POOL_SIZE)),
        SelectorSpec("neighbor_prev12", lambda case: neighbor_previous_first(case, POOL_SIZE)),
        SelectorSpec("tail_prev12", lambda case: tail_previous_first(case, POOL_SIZE)),
        SelectorSpec("tail_anti_prev12", lambda case: tail_anti_previous(case, POOL_SIZE)),
        SelectorSpec("zone_4422_rank12", lambda case: zone_quota(case, ZONE_QUOTAS_4422)),
        SelectorSpec("zone_3333_rank12", lambda case: zone_quota(case, ZONE_QUOTAS_3333)),
        SelectorSpec("tail_spread_rank12", lambda case: tail_spread(case, POOL_SIZE)),
        SelectorSpec("source_low_blend12", lambda case: source_low_blend(case, POOL_SIZE)),
        SelectorSpec("prev_tail_low12", lambda case: prev_tail_low(case, POOL_SIZE)),
    ]


def lowest_numbers(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(case, lambda number: (number,), size)


def highest_numbers(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(case, lambda number: (-number,), size)


def ranked_numbers(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(case, lambda number: (-source_rank_score(case, number), number), size)


def intersection_first(case: PeriodLike, size: int) -> tuple[int, ...]:
    both = set(case.fusion_pool12) & set(case.residual_pool12)
    return take_sorted(case, lambda number: (number not in both, -source_rank_score(case, number), number), size)


def low_intersection(case: PeriodLike, size: int) -> tuple[int, ...]:
    both = set(case.fusion_pool12) & set(case.residual_pool12)
    return take_sorted(case, lambda number: (number not in both, number), size)


def previous_first(case: PeriodLike, size: int) -> tuple[int, ...]:
    both = set(case.fusion_pool12) & set(case.residual_pool12)
    return take_sorted(
        case,
        lambda number: (number not in case.previous, number not in both, -source_rank_score(case, number), number),
        size,
    )


def anti_previous_first(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(case, lambda number: (number in case.previous, -source_rank_score(case, number), number), size)


def recent2_first(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(
        case,
        lambda number: (-recent2_count(case, number), -source_rank_score(case, number), number),
        size,
    )


def recent2_cold_first(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(
        case,
        lambda number: (recent2_count(case, number), -source_rank_score(case, number), number),
        size,
    )


def neighbor_previous_first(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(
        case,
        lambda number: (-neighbor_prev_score(case, number), -source_rank_score(case, number), number),
        size,
    )


def tail_previous_first(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(
        case,
        lambda number: (-tail_prev_count(case, number), -source_rank_score(case, number), number),
        size,
    )


def tail_anti_previous(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(
        case,
        lambda number: (tail_prev_count(case, number), -source_rank_score(case, number), number),
        size,
    )


def zone_quota(case: PeriodLike, quotas: Sequence[tuple[int, int, int]]) -> tuple[int, ...]:
    selected: list[int] = []
    for start, end, quota in quotas:
        zone_numbers = [
            number
            for number in union_numbers(case)
            if start <= number <= end and number not in selected
        ]
        zone_numbers.sort(key=lambda number: (-source_rank_score(case, number), number))
        selected.extend(zone_numbers[:quota])
    if len(selected) < POOL_SIZE:
        fill = [number for number in ranked_union(case) if number not in selected]
        selected.extend(fill[: POOL_SIZE - len(selected)])
    return validate_pool(tuple(selected[:POOL_SIZE]), case)


def tail_spread(case: PeriodLike, size: int) -> tuple[int, ...]:
    selected: list[int] = []
    ranked = list(ranked_union(case))
    for number in ranked:
        if number % 10 not in {item % 10 for item in selected}:
            selected.append(number)
        if len(selected) == size:
            return tuple(selected)
    selected.extend(number for number in ranked if number not in selected)
    return validate_pool(tuple(selected[:size]), case)


def source_low_blend(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(case, lambda number: (-blend_score(case, number), number), size)


def prev_tail_low(case: PeriodLike, size: int) -> tuple[int, ...]:
    return take_sorted(
        case,
        lambda number: (-tail_prev_count(case, number), number not in case.previous, number),
        size,
    )


def take_sorted(
    case: PeriodLike,
    key_func: Callable[[int], tuple[object, ...]],
    size: int,
) -> tuple[int, ...]:
    return validate_pool(tuple(sorted(union_numbers(case), key=key_func)[:size]), case)


def validate_pool(numbers: tuple[int, ...], case: PeriodLike) -> tuple[int, ...]:
    if len(numbers) != POOL_SIZE:
        raise ValueError(f"{case.period}: expected {POOL_SIZE} numbers, got {len(numbers)}")
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"{case.period}: duplicated selector output {numbers}")
    if not set(numbers).issubset(set(union_numbers(case))):
        raise ValueError(f"{case.period}: selector output outside union {numbers}")
    return numbers


def union_numbers(case: PeriodLike) -> tuple[int, ...]:
    return tuple(dict.fromkeys(case.fusion_pool12 + case.residual_pool12))


def ranked_union(case: PeriodLike) -> tuple[int, ...]:
    return tuple(sorted(union_numbers(case), key=lambda number: (-source_rank_score(case, number), number)))


def source_rank_score(case: PeriodLike, number: int) -> float:
    score = 0.0
    if number in case.fusion_pool12:
        score += POOL_SIZE + 1 - case.fusion_pool12.index(number)
    if number in case.residual_pool12:
        score += POOL_SIZE + 1 - case.residual_pool12.index(number)
    return score


def recent2_count(case: PeriodLike, number: int) -> int:
    return int(number in case.previous) + int(number in case.prev_previous)


def neighbor_prev_score(case: PeriodLike, number: int) -> int:
    return sum(valid_anchor(number - offset) in case.previous for offset in NEIGHBOR_OFFSETS)


def valid_anchor(number: int) -> int:
    return number if MIN_NUMBER <= number <= MAX_NUMBER else -1


def tail_prev_count(case: PeriodLike, number: int) -> int:
    tail = number % 10
    return sum(item % 10 == tail for item in case.previous)


def blend_score(case: PeriodLike, number: int) -> float:
    low_component = (MAX_NUMBER + 1 - number) / MAX_NUMBER
    return source_rank_score(case, number) + low_component * POOL_SIZE


def low_cutoff() -> float:
    return MAX_NUMBER / HALF_SPLIT
