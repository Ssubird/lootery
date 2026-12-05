"""Calibration metrics for 80-number multi-label probability models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CalibrationBin:
    left: float
    right: float
    count: int
    confidence: float
    accuracy: float


def _as_flat_arrays(probabilities: Sequence[Sequence[float]], labels: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if probs.shape != y.shape:
        raise ValueError(f"probabilities and labels shape mismatch: {probs.shape} vs {y.shape}")
    if probs.size == 0:
        raise ValueError("empty probability arrays")
    probs = np.clip(probs, 0.0, 1.0)
    return probs, y


def brier_score(probabilities: Sequence[Sequence[float]], labels: Sequence[Sequence[int]]) -> float:
    probs, y = _as_flat_arrays(probabilities, labels)
    return float(np.mean((probs - y) ** 2))


def calibration_bins(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[Sequence[int]],
    bins: int = 10,
) -> list[CalibrationBin]:
    probs, y = _as_flat_arrays(probabilities, labels)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[CalibrationBin] = []
    for index in range(bins):
        left, right = float(edges[index]), float(edges[index + 1])
        if index == bins - 1:
            mask = (probs >= left) & (probs <= right)
        else:
            mask = (probs >= left) & (probs < right)
        count = int(mask.sum())
        if count == 0:
            rows.append(CalibrationBin(left, right, 0, 0.0, 0.0))
            continue
        rows.append(
            CalibrationBin(
                left=left,
                right=right,
                count=count,
                confidence=float(probs[mask].mean()),
                accuracy=float(y[mask].mean()),
            )
        )
    return rows


def expected_calibration_error(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[Sequence[int]],
    bins: int = 10,
) -> float:
    rows = calibration_bins(probabilities, labels, bins)
    total = sum(row.count for row in rows)
    if total == 0:
        return 0.0
    return float(sum(row.count * abs(row.confidence - row.accuracy) for row in rows) / total)


def calibration_report(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[Sequence[int]],
    bins: int = 10,
) -> dict[str, Any]:
    rows = calibration_bins(probabilities, labels, bins)
    return {
        "brier": round(brier_score(probabilities, labels), 6),
        "ece": round(expected_calibration_error(probabilities, labels, bins), 6),
        "bins": [row.__dict__ for row in rows],
    }
