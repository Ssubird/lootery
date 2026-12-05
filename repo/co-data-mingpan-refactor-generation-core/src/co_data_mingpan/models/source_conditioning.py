"""Utilities for conditioning LotteryGPT on project source lines.

Historical ``NumberSource`` rows are predictions for a period with the actual
numbers attached later for scoring.  This module only extracts ranked numbers;
it never reads ``actual_numbers`` for conditioning.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.source_set import SourceSet

DEFAULT_CONDITIONING_SOURCES = (
    "data_line",
    "fusion_line",
    "residual_attention_line",
    "codex_target20",
)


def source_rankings_by_period(
    sources: Sequence[NumberSource],
    source_names: Sequence[str] = DEFAULT_CONDITIONING_SOURCES,
    *,
    top_k: int = 20,
) -> dict[str, tuple[tuple[int, ...], ...]]:
    keep = tuple(str(name) for name in source_names)
    keep_set = set(keep)
    by_period: dict[str, dict[str, tuple[int, ...]]] = defaultdict(dict)
    for source in sources:
        if source.name not in keep_set:
            continue
        by_period[str(source.period)][source.name] = tuple(int(number) for number in source.ranked_numbers[:top_k])
    result: dict[str, tuple[tuple[int, ...], ...]] = {}
    for period, by_name in by_period.items():
        ordered = tuple(by_name[name] for name in keep if name in by_name)
        if ordered:
            result[period] = ordered
    return result


def current_source_rankings(
    source_set: SourceSet,
    source_names: Sequence[str] = DEFAULT_CONDITIONING_SOURCES,
    *,
    top_k: int = 20,
) -> tuple[tuple[int, ...], ...]:
    by_name = source_set.by_name()
    rows = []
    for name in source_names:
        source = by_name.get(str(name))
        if source is not None:
            rows.append(tuple(int(number) for number in source.ranked_numbers[:top_k]))
    return tuple(rows)


def source_coverage_report(
    mapping: Mapping[str, Sequence[Sequence[int]]],
    periods: Sequence[str],
) -> dict[str, object]:
    periods = [str(period) for period in periods]
    covered = [period for period in periods if period in mapping]
    counts = [len(mapping[period]) for period in covered]
    return {
        "period_count": len(periods),
        "covered_period_count": len(covered),
        "coverage_rate": round(len(covered) / max(1, len(periods)), 6),
        "avg_sources_per_covered_period": round(sum(counts) / max(1, len(counts)), 6),
        "first_covered_period": covered[0] if covered else None,
        "last_covered_period": covered[-1] if covered else None,
    }
