"""Exact matched-null summaries for spread-constrained anchor selection."""

from __future__ import annotations

import statistics
from typing import Any, Mapping, Sequence

from co_data_mingpan.evaluation.constrained_null import (
    ConstraintSpec,
    matched_anchor_expected,
    matched_band_expected,
)

NUMBER_MAX = 80
SPREAD_DISTANCE = 4
RECENT_WINDOW = 12
SHORT_WINDOW = 6
NULL_ID = "matched_spread_anchor_null_v1"


def summarize_with_lift(rows: Sequence[Mapping[str, Any]], count: int) -> dict[str, Any]:
    anchor_hits = [int(row["anchor_hits"]) for row in rows]
    band_hits = [int(row["band_hits"]) for row in rows]
    actuals = [frozenset(int(value) for value in row["actual"]) for row in rows]
    expected_anchor = [random_anchor_expected(actual, count) for actual in actuals]
    expected_band = [random_band_expected(actual, count) for actual in actuals]
    unconstrained_anchor = [unconstrained_anchor_expected(actual, count) for actual in actuals]
    unconstrained_band = [unconstrained_band_expected(actual, count) for actual in actuals]
    return {
        "periods": len(rows),
        "avg_anchor_hits": _average(anchor_hits),
        "recent_avg_anchor_hits": _average(anchor_hits[-RECENT_WINDOW:]),
        "short_avg_anchor_hits": _average(anchor_hits[-SHORT_WINDOW:]),
        "avg_band_hits": _average(band_hits),
        "recent_avg_band_hits": _average(band_hits[-RECENT_WINDOW:]),
        "expected_anchor_hits": _average(expected_anchor),
        "expected_band_hits": _average(expected_band),
        "null_id": NULL_ID,
        "min_distance": SPREAD_DISTANCE,
        "deprecated_unconstrained_anchor_hits": _average(unconstrained_anchor),
        "deprecated_unconstrained_band_hits": _average(unconstrained_band),
        "avg_anchor_lift": round(_average(anchor_hits) - _average(expected_anchor), 4),
        "avg_band_lift": round(_average(band_hits) - _average(expected_band), 4),
        "zero_anchor": sum(value == 0 for value in anchor_hits),
        "all_anchor_success": sum(value >= count for value in anchor_hits),
        "last6_anchor_hits": anchor_hits[-SHORT_WINDOW:],
        "last6_band_hits": band_hits[-SHORT_WINDOW:],
    }


def random_anchor_expected(actual: frozenset[int], count: int) -> float:
    successful = frozenset(number for number in range(1, NUMBER_MAX + 1) if _anchor_success(number, actual))
    return matched_anchor_expected(ConstraintSpec(NUMBER_MAX, count, SPREAD_DISTANCE), successful)


def random_band_expected(actual: frozenset[int], count: int) -> float:
    return matched_band_expected(ConstraintSpec(NUMBER_MAX, count, SPREAD_DISTANCE), actual)


def unconstrained_anchor_expected(actual: frozenset[int], count: int) -> float:
    successful = frozenset(number for number in range(1, NUMBER_MAX + 1) if _anchor_success(number, actual))
    return matched_anchor_expected(ConstraintSpec(NUMBER_MAX, count, 1), successful)


def unconstrained_band_expected(actual: frozenset[int], count: int) -> float:
    return matched_band_expected(ConstraintSpec(NUMBER_MAX, count, 1), actual)


def _anchor_success(number: int, actual: frozenset[int]) -> bool:
    return bool({number - 1, number, number + 1} & actual)


def _average(values: Sequence[float | int]) -> float:
    return round(statistics.mean(values), 4) if values else 0.0
