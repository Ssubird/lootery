"""Hit metrics shared by reports and tests."""

from __future__ import annotations

import math
from collections import Counter
from statistics import mean
from typing import Any, Mapping, Sequence

from co_data_mingpan.number_utils import unique_numbers


def hit_count(ticket: Sequence[int], actual: frozenset[int]) -> int:
    return len(set(int(number) for number in ticket) & actual)


def hit_metric(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "avg": 0.0, "ge3": 0, "ge4": 0, "ge5": 0, "zero": 0, "min": 0, "max": 0, "exact": {}}
    exact = dict(sorted(Counter(values).items()))
    return {
        "n": len(values),
        "avg": round(mean(values), 4),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "zero": sum(value == 0 for value in values),
        "min": min(values),
        "max": max(values),
        "exact": exact,
    }


def ticket_metric(period_tickets: Mapping[str, Sequence[int]], actual_map: Mapping[str, frozenset[int]]) -> dict[str, Any]:
    settled = [
        (ticket, actual_map[period])
        for period, ticket in sorted(period_tickets.items(), key=lambda item: int(item[0]))
        if period in actual_map
    ]
    hits = [hit_count(ticket, actual) for ticket, actual in settled]
    sizes = [len(set(int(number) for number in ticket)) for ticket, _actual in settled]
    return {**hit_metric(hits), **random_adjustment(hits, sizes)}


def random_adjustment(
    hits: Sequence[int], ticket_sizes: Sequence[int], *, population_size: int = 80, draw_size: int = 20,
) -> dict[str, Any]:
    if len(hits) != len(ticket_sizes):
        raise ValueError("hits and ticket_sizes must have equal length")
    if not hits:
        return {
            "random_expected": 0.0,
            "random_variance": 0.0,
            "lift_vs_random": 0.0,
            "z_vs_random": 0.0,
            "p_one_sided": 1.0,
        }
    expectations = [size * draw_size / population_size for size in ticket_sizes]
    variances = [hypergeometric_variance(population_size, draw_size, size) for size in ticket_sizes]
    total_excess = sum(hits) - sum(expectations)
    total_variance = sum(variances)
    z_score = total_excess / math.sqrt(total_variance) if total_variance > 0 else 0.0
    return {
        "random_expected": round(sum(expectations) / len(expectations), 6),
        "random_variance": round(sum(variances) / len(variances), 6),
        "lift_vs_random": round(total_excess / len(hits), 6),
        "z_vs_random": round(z_score, 6),
        "p_one_sided": round(0.5 * math.erfc(z_score / math.sqrt(2.0)), 6),
    }


def hypergeometric_variance(population_size: int, draw_size: int, ticket_size: int) -> float:
    if not 0 <= ticket_size <= population_size:
        raise ValueError(f"ticket_size outside population: {ticket_size}")
    probability = draw_size / population_size
    return ticket_size * probability * (1.0 - probability) * (population_size - ticket_size) / (population_size - 1)
