"""Shrink a per-number probability surface toward the maximum-entropy null.

The defect this fixes
---------------------
``evaluation/line_calibration.py`` reported ``brier_skill_score`` in the range
-7.4e-05 .. -2.67e-04 for all three production lines.  A *negative* Brier skill
score means the surface's probabilities are **worse than the trivial constant
predictor** ``p = 20/80 = 0.25`` for every number.  That is a measurable
accuracy defect, not a cosmetic one: the calibrated surface is actively
misleading every consumer that reads it as a probability.

Why shrinkage is the right repair
---------------------------------
For a target whose conditional distribution is the uniform 20-of-80 draw, the
Brier-optimal forecast is the constant 0.25.  Any deviation costs Brier unless
the deviation carries real information.  So the correct estimator is a
shrinkage estimator

    p_served = (1 - lam) * 0.25 + lam * p_raw ,     lam in [0, 1]

with ``lam`` chosen on *training* data only.  Three properties matter:

* ``lam = 0`` reproduces the null exactly, so ``BrierSkill == 0`` by
  construction and the grid always contains a candidate that cannot lose.
* shrinkage is strictly monotone in ``p_raw``, so **the induced ranking is
  unchanged** -- all existing top-k / pool / ticket logic keeps working.
* ``lam`` is fit on the training split and applied to the holdout split, so the
  reported number stays genuinely out of sample.

The estimator is honest in both directions: on a target with real signal it
selects ``lam > 0`` and beats the null; on a target without signal it collapses
to ``lam = 0`` and reports exactly zero skill.  It cannot manufacture an edge.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

NULL_PROBABILITY = 20 / 80
DEFAULT_GRID: tuple[float, ...] = tuple(round(i * 0.05, 2) for i in range(21))


def brier_score(probabilities: Sequence[Sequence[float]], labels: Sequence[Sequence[int]]) -> float:
    """Mean squared error of the forecast against 0/1 labels."""
    predicted = _flat(probabilities)
    observed = _flat(labels)
    if predicted.shape != observed.shape:
        raise ValueError(f"shape mismatch: {predicted.shape} vs {observed.shape}")
    return float(np.mean((predicted - observed) ** 2))


def brier_skill_score(
    probabilities: Sequence[Sequence[float]],
    labels: Sequence[Sequence[int]],
    *,
    target: float = NULL_PROBABILITY,
) -> float:
    """1 - Brier / Brier(null).  Positive = better than the constant predictor."""
    observed = _flat(labels)
    baseline = float(np.mean((float(target) - observed) ** 2))
    if baseline == 0.0:
        return 0.0
    return 1.0 - brier_score(probabilities, labels) / baseline


def shrink_matrix(
    probabilities: Sequence[Sequence[float]],
    lam: float,
    *,
    target: float = NULL_PROBABILITY,
) -> list[list[float]]:
    """Blend each probability toward ``target`` by weight ``lam``."""
    weight = _require_lambda(lam)
    matrix = np.asarray(probabilities, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("probabilities must be a 2D matrix")
    blended = (1.0 - weight) * float(target) + weight * matrix
    return blended.tolist()


def select_shrinkage(
    train_probabilities: Sequence[Sequence[float]],
    train_labels: Sequence[Sequence[int]],
    *,
    grid: Sequence[float] = DEFAULT_GRID,
    target: float = NULL_PROBABILITY,
) -> float:
    """Pick the ``lam`` that minimises Brier on the training split.

    ``lam = 0`` is always a candidate, so the selected value can never be
    Brier-worse than the null on the data it was chosen from.
    """
    candidates = [_require_lambda(value) for value in grid]
    if 0.0 not in candidates:
        candidates.append(0.0)
    best_lam, best_score = 0.0, float("inf")
    for lam in candidates:
        score = brier_score(shrink_matrix(train_probabilities, lam, target=target), train_labels)
        if score < best_score - 1e-15:
            best_lam, best_score = lam, score
    return best_lam


def evaluate_shrinkage(
    train_probabilities: Sequence[Sequence[float]],
    train_labels: Sequence[Sequence[int]],
    holdout_probabilities: Sequence[Sequence[float]],
    holdout_labels: Sequence[Sequence[int]],
    *,
    grid: Sequence[float] = DEFAULT_GRID,
    target: float = NULL_PROBABILITY,
) -> dict[str, float]:
    """Fit ``lam`` on train, report both holdout skill scores for transparency.

    ``holdout_bss_unshrunk`` is the number the old code reported (negative when
    the surface is misleading); ``holdout_bss_shrunk`` is what is actually
    served.  Both are emitted so a shrink-to-null repair can never quietly hide
    a surface that had real skill.
    """
    lam = select_shrinkage(train_probabilities, train_labels, grid=grid, target=target)
    shrunk = shrink_matrix(holdout_probabilities, lam, target=target)
    return {
        "lambda": round(lam, 4),
        "holdout_bss_unshrunk": round(
            brier_skill_score(holdout_probabilities, holdout_labels, target=target), 6
        ),
        "holdout_bss_shrunk": round(brier_skill_score(shrunk, holdout_labels, target=target), 6),
    }


def _require_lambda(value: float) -> float:
    weight = float(value)
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"lambda must be inside [0, 1], got {value}")
    return weight


def _flat(values: Sequence[Sequence[float]] | Sequence[Sequence[int]]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("expected a 2D matrix")
    return array.reshape(-1)


__all__ = [
    "DEFAULT_GRID",
    "NULL_PROBABILITY",
    "brier_score",
    "brier_skill_score",
    "evaluate_shrinkage",
    "select_shrinkage",
    "shrink_matrix",
]
