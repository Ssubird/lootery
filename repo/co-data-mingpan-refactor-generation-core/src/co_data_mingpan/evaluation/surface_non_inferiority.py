"""Lockbox-safe non-inferiority report for ScoreSurface migration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Iterable, Mapping, Sequence

from co_data_mingpan.constants import KENO8_DRAW_SIZE
from co_data_mingpan.evaluation.non_inferiority import (
    NonInferiorityResult,
    SourcePeriodMetric,
    evaluate_sources,
)
from co_data_mingpan.sources.fusion import rank_fusion_v0
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.native_bundle import (
    DATA_SOURCE,
    FUSION_SOURCE,
    MINGPAN_SOURCE,
    RESIDUAL_SOURCE,
    residual_scores_from_ranking,
)
from co_data_mingpan.sources.score_surface import ranked_from_raw

REQUIRED_SOURCES = (
    MINGPAN_SOURCE,
    DATA_SOURCE,
    FUSION_SOURCE,
    RESIDUAL_SOURCE,
)
BASELINE_ID = "rank_fusion_v0"
REPORT_SCHEMA = "score-surface-non-inferiority-v1"
LEFT_WEIGHT = 0.45
RIGHT_WEIGHT = 0.55


def build_report(
    sources: Sequence[NumberSource],
    *,
    development_periods: Iterable[str],
    target_period: str,
    lockbox_periods: Sequence[str],
) -> dict[str, object]:
    visible = frozenset(str(period) for period in development_periods)
    rows = _paired_rows(sources, visible)
    results = evaluate_sources(rows, required_sources=REQUIRED_SOURCES)
    return {
        "schema_version": REPORT_SCHEMA,
        "target_period": str(target_period),
        "baseline_id": BASELINE_ID,
        "evidence_scope": "historical_walk_forward_development_only",
        "promotion_eligible": False,
        "evidence_status": "shadow",
        "decision_reason": "historical non-inferiority cannot replace preregistered forward evidence",
        "development_periods": sorted(visible, key=int),
        "lockbox_periods": sorted(map(str, lockbox_periods), key=int),
        "input_sha256": _input_fingerprint(sources, visible),
        "sources": {name: asdict(result) for name, result in results.items()},
        "all_historically_non_inferior": all(result.passed for result in results.values()),
    }


def _paired_rows(
    sources: Sequence[NumberSource],
    visible: frozenset[str],
) -> Mapping[str, tuple[SourcePeriodMetric, ...]]:
    grouped = _complete_periods(sources, visible)
    rows = {name: [] for name in REQUIRED_SOURCES}
    for period in sorted(grouped, key=int):
        metrics = _period_metrics(grouped[period])
        for name, metric in metrics.items():
            rows[name].append(metric)
    return {name: tuple(values) for name, values in rows.items()}


def _complete_periods(
    sources: Sequence[NumberSource],
    visible: frozenset[str],
) -> dict[str, dict[str, NumberSource]]:
    grouped: dict[str, dict[str, NumberSource]] = {}
    for source in sources:
        if source.period not in visible or source.name not in REQUIRED_SOURCES:
            continue
        if source.surface is None or source.surface.in_sample or not source.actual_numbers:
            continue
        grouped.setdefault(source.period, {})[source.name] = source
    return {
        period: by_name
        for period, by_name in grouped.items()
        if set(by_name) == set(REQUIRED_SOURCES)
    }


def _period_metrics(by_name: Mapping[str, NumberSource]) -> dict[str, SourcePeriodMetric]:
    actual = _consistent_actuals(by_name)
    mingpan = by_name[MINGPAN_SOURCE]
    data = by_name[DATA_SOURCE]
    mingpan_baseline = ranked_from_raw(_raw_scores(mingpan))
    data_baseline = ranked_from_raw(_raw_scores(data))
    fusion_scores = rank_fusion_v0(
        _score_map(mingpan),
        _score_map(data),
        LEFT_WEIGHT,
        RIGHT_WEIGHT,
    )
    fusion_baseline = _rank_mapping(fusion_scores)
    residual_baseline = ranked_from_raw(residual_scores_from_ranking(fusion_baseline))
    baselines = {
        MINGPAN_SOURCE: mingpan_baseline,
        DATA_SOURCE: data_baseline,
        FUSION_SOURCE: fusion_baseline,
        RESIDUAL_SOURCE: residual_baseline,
    }
    return {
        name: SourcePeriodMetric(
            period=source.period,
            candidate=float(_hits(source.ranked_numbers, actual)),
            baseline=float(_hits(baselines[name], actual)),
        )
        for name, source in by_name.items()
    }


def _consistent_actuals(by_name: Mapping[str, NumberSource]) -> frozenset[int]:
    actuals = {source.actual_numbers for source in by_name.values()}
    if len(actuals) != 1:
        raise ValueError(f"actual mismatch inside non-inferiority period: {sorted(by_name)}")
    return next(iter(actuals))


def _raw_scores(source: NumberSource) -> tuple[float, ...]:
    if source.surface is None:
        raise ValueError(f"{source.name}@{source.period}: ScoreSurface is required")
    return source.surface.raw_scores


def _score_map(source: NumberSource) -> dict[int, float]:
    return {index + 1: score for index, score in enumerate(_raw_scores(source))}


def _rank_mapping(scores: Mapping[int, float]) -> tuple[int, ...]:
    return tuple(sorted(scores, key=lambda number: (-float(scores[number]), int(number))))


def _hits(numbers: Sequence[int], actual: frozenset[int]) -> int:
    return len(set(numbers[:KENO8_DRAW_SIZE]) & actual)


def _input_fingerprint(sources: Sequence[NumberSource], visible: frozenset[str]) -> str:
    payload = [
        {
            "source": source.name,
            "period": source.period,
            "model_hash": source.surface.model_hash,
            "calibrator_id": source.surface.calibrator_id,
            "probabilities": source.surface.probabilities,
            "actual": sorted(source.actual_numbers),
        }
        for source in sources
        if source.period in visible and source.surface is not None
    ]
    canonical = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
