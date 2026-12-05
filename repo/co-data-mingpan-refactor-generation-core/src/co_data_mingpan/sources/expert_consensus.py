"""Rank-weighted consensus over available NumberSource rows."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.sources.models import NumberSource


SOURCE_NAME = "expert_consensus_line"
EXCLUDED_SOURCE_NAMES = {SOURCE_NAME, "residual_attention_line"}
TOP_DEPTH = 12
RANK_BASE = 18.0
DEFAULT_WEIGHT = 1.0
NAME_WEIGHTS = {
    "fusion_line": 1.25,
    "data_line": 1.1,
    "mingpan_line": 1.0,
    "residual_attention_reference": 0.8,
}


def build_expert_consensus_sources(
    *,
    current_sources: Sequence[NumberSource],
    historical_sources: Sequence[NumberSource],
) -> tuple[NumberSource | None, tuple[NumberSource, ...]]:
    historical = tuple(source for row in group_by_period(historical_sources).values() if (source := consensus_for_row(row)))
    current = consensus_for_row(current_sources)
    return current, historical


def consensus_for_row(sources: Sequence[NumberSource]) -> NumberSource | None:
    usable = usable_sources(sources)
    if not usable:
        return None
    scores = consensus_scores(usable)
    if not scores:
        return None
    sample = usable[0]
    return NumberSource.create(
        name=SOURCE_NAME,
        family="expert_consensus",
        period=sample.period,
        ranked_numbers=ranked_numbers(scores),
        actual_numbers=actual_numbers(usable),
        metadata={
            "source_count": len(usable),
            "source_names": [source.name for source in usable],
            "method": "rank-weighted vote using source validation metadata when available",
        },
    )


def usable_sources(sources: Sequence[NumberSource]) -> tuple[NumberSource, ...]:
    return tuple(
        source
        for source in sources
        if source.name not in EXCLUDED_SOURCE_NAMES and len(source.ranked_numbers) >= TOP_DEPTH
    )


def consensus_scores(sources: Sequence[NumberSource]) -> dict[int, float]:
    scores: dict[int, float] = {}
    for source in sources:
        weight = source_weight(source)
        for rank, number in enumerate(source.top(TOP_DEPTH), start=1):
            scores[number] = scores.get(number, 0.0) + weight * max(1.0, RANK_BASE - rank)
    return scores


def source_weight(source: NumberSource) -> float:
    metric = metric_from(source)
    avg = float(metric.get("avg", 0.0) or 0.0)
    if avg > 0:
        n = max(float(metric.get("n", 0.0) or 0.0), 1.0)
        ge5 = float(metric.get("ge5", 0.0) or 0.0)
        ge4 = float(metric.get("ge4", 0.0) or 0.0)
        return avg + ge5 / n + 0.5 * ge4 / n
    return NAME_WEIGHTS.get(source.name, DEFAULT_WEIGHT)


def metric_from(source: NumberSource) -> Mapping[str, Any]:
    metadata = source.metadata or {}
    metric = metadata.get("metric", {})
    return metric if isinstance(metric, Mapping) else {}


def ranked_numbers(scores: Mapping[int, float]) -> tuple[int, ...]:
    seeded = sorted(scores, key=lambda number: (-scores[number], number))
    return tuple(seeded + [number for number in all_numbers() if number not in scores])


def actual_numbers(sources: Sequence[NumberSource]) -> frozenset[int]:
    actuals = {source.actual_numbers for source in sources if source.actual_numbers}
    if len(actuals) > 1:
        period = sources[0].period
        raise ValueError(f"expert consensus actual mismatch at {period}")
    return next(iter(actuals), frozenset())


def group_by_period(sources: Sequence[NumberSource]) -> dict[str, tuple[NumberSource, ...]]:
    grouped: dict[str, list[NumberSource]] = defaultdict(list)
    for source in sources:
        grouped[source.period].append(source)
    return {period: tuple(rows) for period, rows in grouped.items()}


def all_numbers() -> range:
    return range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1)
