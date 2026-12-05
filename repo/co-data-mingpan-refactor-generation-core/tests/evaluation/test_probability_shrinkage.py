"""Tests for shrinkage toward the maximum-entropy null.

The contract that matters: shrinking must never be worse than the constant
predictor on the split used to fit it, must preserve the induced ranking, and
must report the raw (unshrunk) skill alongside so a real signal cannot be hidden.
"""

from __future__ import annotations

import pytest

from co_data_mingpan.evaluation.probability_shrinkage import (
    DEFAULT_GRID,
    NULL_PROBABILITY,
    brier_score,
    brier_skill_score,
    evaluate_shrinkage,
    select_shrinkage,
    shrink_matrix,
)


def _null_surface(periods: int, labels_all: int = 20):
    probs = [[NULL_PROBABILITY] * 80 for _ in range(periods)]
    labels = [[1] * labels_all + [0] * (80 - labels_all) for _ in range(periods)]
    return probs, labels


def test_brier_skill_of_the_null_is_exactly_zero() -> None:
    probs, labels = _null_surface(12)
    assert brier_skill_score(probs, labels) == pytest.approx(0.0, abs=1e-12)


def test_shrink_with_zero_lambda_is_the_null() -> None:
    probs = [[0.5] * 40 + [0.0] * 40]
    shrunk = shrink_matrix(probs, 0.0)
    assert shrunk[0] == pytest.approx([NULL_PROBABILITY] * 80)


def test_shrink_with_full_lambda_is_identity() -> None:
    probs = [[0.4] * 20 + [0.2] * 60]
    shrunk = shrink_matrix(probs, 1.0)
    for got, want in zip(shrunk[0], probs[0]):
        assert got == pytest.approx(want, abs=1e-15)


def test_shrink_preserves_probability_mass_when_input_is_on_mass() -> None:
    """A surface that already sums to the draw size stays on it for every lambda."""
    probs = [[0.4] * 20 + [0.2] * 60]  # sums to 8 + 12 = 20
    assert sum(probs[0]) == pytest.approx(20.0)
    for lam in DEFAULT_GRID:
        assert sum(shrink_matrix(probs, lam)[0]) == pytest.approx(20.0, abs=1e-12)


def test_shrink_preserves_order_relations() -> None:
    """Shrinking is monotone: a > b implies shrunk(a) >= shrunk(b), so ranking survives."""
    probs = [[0.9, 0.5, 0.3, 0.1, 0.05] + [0.2] * 75]
    for lam in DEFAULT_GRID:
        shrunk = shrink_matrix(probs, lam)[0]
        for i in range(80):
            for j in range(80):
                if probs[0][i] > probs[0][j]:
                    assert shrunk[i] >= shrunk[j] - 1e-15


def test_lambda_outside_unit_interval_is_rejected() -> None:
    with pytest.raises(ValueError):
        shrink_matrix([[0.25] * 80], 1.5)
    with pytest.raises(ValueError):
        shrink_matrix([[0.25] * 80], -0.1)


def test_a_null_surface_selects_zero_shrinkage() -> None:
    probs, labels = _null_surface(20)
    assert select_shrinkage(probs, labels) == 0.0


def test_an_uninformative_surface_has_zero_skill_shrunk_and_nonpositive_raw() -> None:
    """Surface concentrates on numbers 1-20; the draw hits 61-80 instead."""
    probs = [[0.4] * 20 + [0.2] * 60 for _ in range(20)]
    labels = [[0] * 60 + [1] * 20 for _ in range(20)]
    result = evaluate_shrinkage(probs, labels, probs, labels)
    assert result["lambda"] == 0.0
    assert result["holdout_bss_shrunk"] == pytest.approx(0.0, abs=1e-9)
    assert result["holdout_bss_unshrunk"] < 0.0


def test_an_informative_surface_keeps_its_skill() -> None:
    probs = [[0.6] * 20 + [(20 - 20 * 0.6) / 60] * 60 for _ in range(30)]
    labels = [[1] * 20 + [0] * 60 for _ in range(30)]
    result = evaluate_shrinkage(probs, labels, probs, labels)
    assert result["lambda"] == 1.0
    assert result["holdout_bss_shrunk"] > 0.5


def test_skill_is_reported_for_both_the_raw_and_the_shrunk_surface() -> None:
    probs = [[0.4] * 20 + [0.2] * 60 for _ in range(10)]
    labels = [[1] * 20 + [0] * 60 for _ in range(10)]
    result = evaluate_shrinkage(probs, labels, probs, labels)
    assert set(result) >= {"lambda", "holdout_bss_unshrunk", "holdout_bss_shrunk"}


def test_brier_score_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        brier_score([[0.25] * 80], [[0] * 79])


def test_shrinking_never_increases_brier_on_the_fitting_data() -> None:
    """lambda=0 is always in the grid, so the fitted shrinkage cannot lose."""
    probs = [[0.45] * 20 + [0.1875] * 60 for _ in range(15)]
    labels = [[1] * 20 + [0] * 60 for _ in range(15)]
    lam = select_shrinkage(probs, labels)
    shrunk = shrink_matrix(probs, lam)
    assert brier_score(shrunk, labels) <= brier_score(probs, labels) + 1e-12
