"""Tests for evidence-gated regime switching.

The contract that matters: it must be silent on stationary data (pooled, fully
shrunk) and must fire on a genuine distribution change. A switch driven by a clock
or by a chance fluctuation is the failure mode this module exists to prevent.
"""

from __future__ import annotations

import numpy as np
import pytest

from co_data_mingpan.evaluation.regime_policy import (
    DEFAULT_ALPHA,
    MIN_SEGMENT_PERIODS,
    NULL_PROBABILITY,
    chi_square_sf,
    counts_from_draws,
    estimate_regime,
    fit_probabilities,
    two_sample_p_value,
)

SEED = 20261025


def _uniform_draws(n: int, rng: np.random.Generator) -> list[list[int]]:
    return [[int(v) for v in sorted(rng.choice(80, size=20, replace=False) + 1)] for _ in range(n)]


def _drifted_draws(n: int, drift: int, injected: set[int], rng: np.random.Generator) -> list[list[int]]:
    """Uniform draws, then ``drift`` periods in which every injected number always appears."""
    draws = _uniform_draws(n - drift, rng)
    pool = np.array([value for value in range(1, 81) if value not in injected])
    fill = 20 - len(injected)
    for _ in range(drift):
        numbers = set(injected) | {int(v) for v in rng.choice(pool, size=fill, replace=False)}
        draws.append(sorted(numbers))
    return draws


def test_stationary_history_stays_pooled_and_fully_shrunk() -> None:
    rng = np.random.default_rng(SEED)
    decision = estimate_regime(_uniform_draws(600, rng), recent_window=120)
    assert decision.mode == "pooled"
    assert decision.shrinkage == 0.0
    assert decision.window is None


def test_stationary_pooled_output_is_exactly_uniform() -> None:
    rng = np.random.default_rng(SEED)
    draws = _uniform_draws(600, rng)
    decision = estimate_regime(draws, recent_window=120)
    probs = fit_probabilities(draws, decision)
    assert np.allclose(probs, NULL_PROBABILITY, atol=1e-12)
    assert probs.sum() == pytest.approx(20.0, abs=1e-9)


def test_a_real_regime_change_is_detected() -> None:
    rng = np.random.default_rng(SEED)
    draws = _drifted_draws(600, drift=120, injected={1, 2, 3, 4, 5, 6, 7, 8}, rng=rng)
    decision = estimate_regime(draws, recent_window=120)
    assert decision.mode == "segmented"
    assert decision.window == 120
    assert decision.shrinkage == 1.0
    assert decision.change_p_value <= DEFAULT_ALPHA
    assert decision.bias_log10_bf > 2.0


def test_segmented_fit_actually_follows_the_drift() -> None:
    rng = np.random.default_rng(SEED)
    injected = {1, 2, 3, 4, 5, 6, 7, 8}
    draws = _drifted_draws(600, drift=120, injected=injected, rng=rng)
    decision = estimate_regime(draws, recent_window=120)
    probs = fit_probabilities(draws, decision)
    assert probs.sum() == pytest.approx(20.0, abs=1e-9)
    # the injected numbers must be ranked above the untouched ones
    top = set(np.argsort(-probs)[:8] + 1)
    assert len(top & injected) >= 6


def test_short_history_is_pooled_not_segmented() -> None:
    rng = np.random.default_rng(SEED)
    decision = estimate_regime(_uniform_draws(50, rng), recent_window=120)
    assert decision.mode == "pooled"
    assert "shorter than one recent window" in decision.reason


def test_recent_window_below_minimum_is_rejected() -> None:
    rng = np.random.default_rng(SEED)
    with pytest.raises(ValueError):
        estimate_regime(_uniform_draws(300, rng), recent_window=MIN_SEGMENT_PERIODS - 1)


def test_empty_history_is_rejected() -> None:
    with pytest.raises(ValueError):
        estimate_regime([], recent_window=120)


def test_two_sample_p_value_is_near_one_for_identical_windows() -> None:
    rng = np.random.default_rng(SEED)
    draws = _uniform_draws(240, rng)
    counts = counts_from_draws(draws)
    assert two_sample_p_value(counts, counts) > 0.99


def test_two_sample_p_value_is_tiny_for_disjoint_support() -> None:
    left = np.zeros(80)
    right = np.zeros(80)
    left[:40] = 40.0
    right[40:] = 40.0
    assert two_sample_p_value(left, right) < 1e-20


def test_chi_square_sf_matches_known_values() -> None:
    assert chi_square_sf(0.0, 10) == 1.0
    assert chi_square_sf(79.0, 79) == pytest.approx(0.48, abs=0.05)
    assert chi_square_sf(200.0, 79) < 1e-10


def test_counts_reject_out_of_range_numbers() -> None:
    with pytest.raises(ValueError):
        counts_from_draws([[0, 1, 2]])
    with pytest.raises(ValueError):
        counts_from_draws([[1, 2, 81]])


def test_decision_serialises_for_the_report() -> None:
    rng = np.random.default_rng(SEED)
    payload = estimate_regime(_uniform_draws(400, rng)).as_dict()
    assert payload["mode"] in {"pooled", "segmented"}
    assert "reason" in payload and payload["reason"]
    assert "shrinkage" in payload
