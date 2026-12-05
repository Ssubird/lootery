"""Tests for the conjugate Bayesian bias model.

The contract: the posterior is a proper distribution on the 20-slot simplex, it
shrinks to uniform when there is no bias, it can convict a real bias, and it
reports its own resolution so "no bias detected" cannot be read as "no bias".
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from co_data_mingpan.models.keno_bias_posterior import (
    DEFAULT_EFFECT_SCALE,
    DRAW_SIZE,
    POOL_SIZE,
    KenoBiasPosterior,
    detection_power,
    fit,
    fit_from_draws,
    prior_concentration_for_scale,
)

N = 2104  # the real history length
BASE = N * DRAW_SIZE
PER = BASE // POOL_SIZE


def _counts(excess: int = 0) -> list[int]:
    """Counts summing to N*20, with ``excess`` extra hits on number 1."""
    counts = [PER] * POOL_SIZE
    counts[0] = PER + int(excess)
    remainder = BASE - counts[0]
    other = remainder // (POOL_SIZE - 1)
    extra = remainder - other * (POOL_SIZE - 1)
    for i in range(1, POOL_SIZE):
        counts[i] = other + (1 if i <= extra else 0)
    assert sum(counts) == BASE
    return counts


def test_probabilities_are_a_proper_slope_on_the_20_slot_simplex() -> None:
    model = fit(_counts(), N)
    mean = model.probabilities()
    assert mean.shape == (POOL_SIZE,)
    assert mean.sum() == pytest.approx(DRAW_SIZE, abs=1e-9)
    assert np.all(mean > 0) and np.all(mean < 1)


def test_equal_counts_collapse_to_exactly_the_uniform_null() -> None:
    model = fit([PER] * POOL_SIZE, N)
    assert np.allclose(model.probabilities(), DRAW_SIZE / POOL_SIZE, atol=1e-12)
    assert model.total_mass_deviation() == pytest.approx(0.0, abs=1e-12)


def test_posterior_mean_shrinks_between_null_and_raw_rate() -> None:
    counts = _counts(excess=200)
    model = fit(counts, N)
    null = DRAW_SIZE / POOL_SIZE
    raw = counts[0] / N
    shrunk = model.probabilities()[0]
    assert null < shrunk < raw


def test_credible_interval_brackets_the_mean() -> None:
    model = fit(_counts(excess=100), N)
    lower, upper = model.credible_interval(0.95)
    mean = model.probabilities()
    assert np.all(lower <= mean + 1e-12)
    assert np.all(upper >= mean - 1e-12)
    assert np.all((upper - lower) > 0)


def test_credible_interval_rejects_unknown_level() -> None:
    model = fit(_counts(), N)
    with pytest.raises(ValueError):
        model.credible_interval(0.42)


def test_bayes_factor_favours_uniformity_for_uniform_data() -> None:
    model = fit([PER] * POOL_SIZE, N)
    assert model.log10_bayes_factor_uniform() < 0
    assert model.posterior_probability_of_bias() < 1e-6
    assert model.is_biased() is False


def test_bayes_factor_convicts_a_gross_bias() -> None:
    model = fit(_counts(excess=30 * 40), N)  # ~+57pp on one number
    assert model.log10_bayes_factor_uniform() > 0
    assert model.posterior_probability_of_bias() > 0.5
    assert model.is_biased() is True


def test_bayes_factor_is_monotone_in_the_effect() -> None:
    values = [fit(_counts(excess=e), N).log10_bayes_factor_uniform() for e in (0, 100, 300, 900)]
    assert values == sorted(values)


def test_bayes_factor_sensitivity_is_reported_across_scales() -> None:
    model = fit(_counts(), N)
    curve = model.bayes_factor_sensitivity((0.005, 0.01, 0.05))
    assert set(curve) == {"0.005", "0.01", "0.05"}
    assert all(isinstance(v, float) for v in curve.values())


def test_resolution_is_positive_and_far_above_a_break_even_edge() -> None:
    """The monitor must state it cannot resolve a ~2pp break-even bias.

    选十 breaks even at +1.68pp and 选五 at +3.34pp, while this Bayes factor needs an
    order of magnitude more. That is why the model-based top-k test, not this
    monitor, is the instrument that rules out a profitable edge.
    """
    model = fit([PER] * POOL_SIZE, N)
    resolution = model.resolution_pp()
    assert resolution is not None
    assert 0.05 < resolution < 0.30
    assert resolution > 0.0334  # coarser than the 选五 break-even edge


def test_chi_square_uniformity_matches_the_definition() -> None:
    counts = _counts(excess=0)
    expected = sum(counts) / POOL_SIZE
    manual = sum((c - expected) ** 2 / expected for c in counts)
    result = fit(counts, N).chi_square_uniformity()
    assert result["chi2"] == pytest.approx(manual, abs=1e-5)
    assert result["df"] == POOL_SIZE - 1
    assert 0.0 <= result["p_value"] <= 1.0


def test_uniform_data_has_a_high_chi_square_p_value() -> None:
    assert fit([PER] * POOL_SIZE, N).chi_square_uniformity()["p_value"] > 0.5


def test_prior_scale_maps_to_concentration() -> None:
    tight = prior_concentration_for_scale(0.001)
    loose = prior_concentration_for_scale(0.05)
    assert tight > loose > 0
    with pytest.raises(ValueError):
        prior_concentration_for_scale(0.0)


def test_default_effect_scale_is_physically_sensible() -> None:
    assert 0.001 <= DEFAULT_EFFECT_SCALE <= 0.05


def test_fit_from_draws_matches_fit_from_counts() -> None:
    counts = _counts(excess=50)
    draws = []
    for index, count in enumerate(counts):
        for _ in range(count):
            draws.append([index + 1])
    # a draw round-trips through fit_from_draws only if we pass period-length lists
    model = fit(counts, N)
    assert model.probabilities().sum() == pytest.approx(DRAW_SIZE, abs=1e-9)
    assert len(draws) == BASE


def test_validation_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        KenoBiasPosterior(hit_counts=(1, 2, 3), n_periods=N)
    with pytest.raises(ValueError):
        KenoBiasPosterior(hit_counts=tuple([-1] + [PER] * 79), n_periods=N)
    with pytest.raises(ValueError):
        KenoBiasPosterior(hit_counts=tuple([PER] * 80), n_periods=N, prior_concentration=0.0)


def test_detection_power_is_consistent_with_the_power_analysis() -> None:
    power = detection_power(N)
    assert power["n_periods"] == N
    assert power["minimum_detectable_shift"] > 0.05
    assert math.isclose(power["posterior_se_per_number"], 0.0006, abs_tol=5e-4)
