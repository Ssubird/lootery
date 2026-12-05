"""Structured paired non-inferiority evidence for source surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

NON_INFERIORITY_MARGIN = -0.05
MIN_FORWARD_PERIODS = 120
BOOTSTRAP_RESAMPLES = 5_000
PERMUTATION_RESAMPLES = 20_000
SEED = 20260807


@dataclass(frozen=True)
class SourcePeriodMetric:
    period: str
    candidate: float
    baseline: float


@dataclass(frozen=True)
class NonInferiorityResult:
    source: str
    periods: tuple[str, ...]
    margin: float
    mean_delta: float
    ci95: tuple[float, float]
    paired_permutation_p: float
    passed: bool
    decision: str
    sampling_unit: str = "period"


def evaluate_source(
    source: str,
    rows: Sequence[SourcePeriodMetric],
    *,
    margin: float = NON_INFERIORITY_MARGIN,
) -> NonInferiorityResult:
    ordered = _validate_rows(rows)
    differences = np.asarray(
        [row.candidate - row.baseline for row in ordered],
        dtype=float,
    )
    ci95 = _period_bootstrap_ci(differences)
    permutation_p = _paired_permutation_p(differences)
    enough_periods = len(ordered) >= MIN_FORWARD_PERIODS
    passed = enough_periods and ci95[0] > margin
    decision = "non_inferior" if passed else "observation_only"
    return NonInferiorityResult(
        source=str(source),
        periods=tuple(row.period for row in ordered),
        margin=float(margin),
        mean_delta=float(differences.mean()),
        ci95=ci95,
        paired_permutation_p=permutation_p,
        passed=passed,
        decision=decision,
    )


def evaluate_sources(
    rows_by_source: Mapping[str, Sequence[SourcePeriodMetric]],
    *,
    required_sources: Sequence[str],
    margin: float = NON_INFERIORITY_MARGIN,
) -> Mapping[str, NonInferiorityResult]:
    missing = set(required_sources) - set(rows_by_source)
    unexpected = set(rows_by_source) - set(required_sources)
    if missing or unexpected:
        raise ValueError(
            f"source set mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    return {
        source: evaluate_source(source, rows_by_source[source], margin=margin)
        for source in required_sources
    }


def _validate_rows(rows: Sequence[SourcePeriodMetric]) -> tuple[SourcePeriodMetric, ...]:
    if not rows:
        raise ValueError("non-inferiority evidence requires settled periods")
    ordered = tuple(sorted(rows, key=lambda row: int(row.period)))
    periods = tuple(row.period for row in ordered)
    if len(set(periods)) != len(periods):
        raise ValueError("non-inferiority periods must be unique")
    if tuple(int(period) for period in periods) != tuple(sorted(map(int, periods))):
        raise ValueError("non-inferiority periods must be sortable")
    return ordered


def _period_bootstrap_ci(differences: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED + differences.size)
    indices = rng.integers(
        0,
        differences.size,
        size=(BOOTSTRAP_RESAMPLES, differences.size),
    )
    means = differences[indices].mean(axis=1)
    lower, upper = np.percentile(means, (2.5, 97.5))
    return float(lower), float(upper)


def _paired_permutation_p(differences: np.ndarray) -> float:
    observed = abs(float(differences.mean()))
    rng = np.random.default_rng(SEED + differences.size + 1)
    extreme = 0
    for _ in range(PERMUTATION_RESAMPLES):
        signs = rng.choice((-1.0, 1.0), size=differences.size)
        extreme += int(abs(float((differences * signs).mean())) >= observed)
    return (extreme + 1) / (PERMUTATION_RESAMPLES + 1)
