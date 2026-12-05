"""Tests for the integrated selector and its evidence-gated switching.

The behaviour that matters: it aggregates by default, it switches only on evidence
that survives a Bonferroni correction, it abstains only when asked, and it never
treats a noisy trailing hit rate as skill.
"""

from __future__ import annotations

import pytest

from co_data_mingpan.prediction import meta_selector


def _rankings() -> dict[str, tuple[int, ...]]:
    return {
        "mingpan": tuple(range(1, 21)) + tuple(range(21, 81)),
        "data": tuple(range(21, 41)) + tuple(range(1, 21)) + tuple(range(41, 81)),
        "fusion": tuple(range(41, 61)) + tuple(range(1, 41)) + tuple(range(61, 81)),
        "residual": tuple(range(61, 81)) + tuple(range(1, 61)),
    }


def test_null_mean_and_sd_match_the_hypergeometric_law() -> None:
    assert meta_selector.null_mean_per_pick(5) == pytest.approx(1.25)
    assert meta_selector.null_mean_per_pick(20) == pytest.approx(5.0)
    assert meta_selector.null_sd_per_period(5) == pytest.approx(0.9434, abs=1e-3)
    assert meta_selector.null_sd_per_period(20) == pytest.approx(1.6876, abs=1e-3)


def test_rrf_prefers_numbers_ranked_highly_by_more_sources() -> None:
    rankings = {
        "a": (1, 2, 3, 4, 5),
        "b": (1, 2, 3, 4, 5),
    }
    assert meta_selector.reciprocal_rank_fusion(rankings)[:5] == (1, 2, 3, 4, 5)


def test_rrf_is_deterministic_and_covers_the_pool() -> None:
    rankings = {name: tuple(reversed(values)) for name, values in _rankings().items()}
    first = meta_selector.reciprocal_rank_fusion(rankings)
    second = meta_selector.reciprocal_rank_fusion(rankings)
    assert first == second
    assert set(first) == set(range(1, 81))


def test_rrf_weights_shift_the_outcome() -> None:
    rankings = {"a": (1, 2, 3, 4, 5) + tuple(range(6, 81)), "b": (80, 79, 78, 77, 76) + tuple(range(1, 76))}
    unweighted = meta_selector.reciprocal_rank_fusion(rankings)
    weighted = meta_selector.reciprocal_rank_fusion(rankings, weights={"b": 10.0})
    assert weighted[0] == 80
    assert unweighted[0] in (1, 80)


def test_rrf_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        meta_selector.reciprocal_rank_fusion({})
    with pytest.raises(ValueError):
        meta_selector.reciprocal_rank_fusion({"a": (0, 1, 2)})
    with pytest.raises(ValueError):
        meta_selector.reciprocal_rank_fusion({"a": (1, 2)}, weights={"a": -1.0})


def test_source_z_is_zero_at_the_null() -> None:
    z = meta_selector.source_z_scores({"a": [1.25] * 400}, pick=5)
    assert z["a"] == pytest.approx(0.0, abs=1e-12)


def test_bonferroni_threshold_tightens_with_more_sources() -> None:
    assert meta_selector.z_threshold(4) > meta_selector.z_threshold(1)
    assert 2.0 < meta_selector.z_threshold(4) < 3.0


def test_default_is_aggregate_when_nothing_is_significant() -> None:
    decision = meta_selector.select(_rankings(), pick=5)
    assert decision.mode == "aggregate"
    assert len(decision.numbers) == 5
    assert "Bonferroni" in decision.reason


def test_a_genuinely_hot_source_takes_over() -> None:
    """A source averaging 2.2 hits per pick over 400 periods is far past the bar."""
    history = {"mingpan": [4] * 400, "data": [1] * 400, "fusion": [1] * 400, "residual": [1] * 400}
    decision = meta_selector.select(_rankings(), pick=5, history=history)
    assert decision.mode == "single"
    assert decision.sources == ("mingpan",)


def test_noisy_trailing_performance_does_not_trigger_a_switch() -> None:
    """Regression guard for the audit-05 leak: mild trailing luck must not switch.

    70 twos and 130 ones is a mean of 1.35 (z ~ 1.5 over 200 periods) -- visibly
    lucky, yet nowhere near the Bonferroni bar of ~2.24 for four sources.
    """
    lucky = [2] * 70 + [1] * 130
    history = {"mingpan": lucky, "data": [1] * 200, "fusion": [1] * 200, "residual": [1] * 200}
    z = meta_selector.source_z_scores(history, pick=5)
    assert 1.0 < z["mingpan"] < meta_selector.z_threshold(4)
    decision = meta_selector.select(_rankings(), pick=5, history=history)
    assert decision.mode == "aggregate"


def test_abstain_only_when_requested() -> None:
    without = meta_selector.select(_rankings(), pick=5, allow_abstain=False)
    with_abstain = meta_selector.select(_rankings(), pick=5, allow_abstain=True)
    assert without.mode == "aggregate"
    assert with_abstain.mode == "abstain"
    assert with_abstain.numbers == ()


def test_decision_serialises_for_a_report() -> None:
    payload = meta_selector.select(_rankings(), pick=5).as_dict()
    assert payload["mode"] == "aggregate"
    assert len(payload["numbers"]) == 5
    assert "threshold" in payload["evidence"]


def test_pick_validation() -> None:
    with pytest.raises(ValueError):
        meta_selector.select(_rankings(), pick=0)
