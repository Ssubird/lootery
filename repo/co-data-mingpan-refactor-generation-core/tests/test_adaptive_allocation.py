"""Tests for per-period adaptive slot allocation."""

from __future__ import annotations

import pytest

from co_data_mingpan.prediction import adaptive_allocation


def _rankings() -> dict[str, tuple[int, ...]]:
    return {
        "fusion": tuple(range(1, 81)),
        "cold": tuple(range(11, 91 - 10)) + tuple(range(1, 11)),
        "residual": tuple(range(21, 81)) + tuple(range(1, 21)),
    }


def test_allocation_respects_total_and_uniqueness() -> None:
    decision = adaptive_allocation.allocate(_rankings(), total=6)
    assert len(decision.numbers) == 6
    assert len(set(decision.numbers)) == 6
    assert sum(decision.counts.values()) == 6


def test_output_is_sorted() -> None:
    decision = adaptive_allocation.allocate(_rankings(), total=6)
    assert list(decision.numbers) == sorted(decision.numbers)


def test_the_best_candidate_overall_is_always_taken() -> None:
    rankings = {"a": tuple(range(1, 81)), "b": tuple(range(50, 81)) + tuple(range(1, 50))}
    decision = adaptive_allocation.allocate(rankings, total=6, weights={"a": 2.0, "b": 1.0})
    assert 1 in decision.numbers


def test_equal_sources_share_slots_roughly_evenly() -> None:
    """With three interchangeable sources the allocator should not favour one."""
    decision = adaptive_allocation.allocate(_rankings(), total=6)
    assert max(decision.counts.values()) - min(decision.counts.values()) <= 2


def test_diminishing_returns_spreads_a_strong_source() -> None:
    """A single very strong source still gives way as its decay accumulates."""
    rankings = {
        "strong": tuple(range(1, 81)),
        "weak": tuple(range(41, 81)) + tuple(range(1, 41)),
    }
    concentrated = adaptive_allocation.allocate(rankings, total=6, decay=1.0, weights={"strong": 5.0})
    spread = adaptive_allocation.allocate(rankings, total=6, decay=0.30, weights={"strong": 5.0})
    assert spread.counts["weak"] >= concentrated.counts["weak"]


def test_agreement_bonus_prefers_corroborated_numbers() -> None:
    """A number two sources rank highly should beat one ranked by a single source."""
    rankings = {
        "a": (1, 2, 3, 4, 5, 6) + tuple(range(21, 81)),
        "b": (1, 20, 30, 40, 50, 60) + tuple(range(7, 20)) + tuple(range(61, 81)),
    }
    with_bonus = adaptive_allocation.allocate(rankings, total=2, agreement_bonus=1.0)
    assert 1 in with_bonus.numbers


def test_counts_are_recorded_per_source() -> None:
    decision = adaptive_allocation.allocate(_rankings(), total=6)
    assert set(decision.counts) == {"fusion", "cold", "residual"}
    assert decision.reason.startswith("adaptive allocation")


def test_validation() -> None:
    with pytest.raises(ValueError):
        adaptive_allocation.allocate({}, total=6)
    with pytest.raises(ValueError):
        adaptive_allocation.allocate(_rankings(), total=0)
    with pytest.raises(ValueError):
        adaptive_allocation.allocate(_rankings(), total=6, decay=0.0)
    with pytest.raises(ValueError):
        adaptive_allocation.allocate(_rankings(), total=6, decay=1.5)


def test_hit_distribution_reports_the_payoff_relevant_tail() -> None:
    dist = adaptive_allocation.hit_distribution([0, 1, 2, 3, 3, 4, 5, 6])
    assert dist["n"] == 8
    assert dist["p_ge3"] == pytest.approx(5 / 8)
    assert dist["p_ge4"] == pytest.approx(3 / 8)
    assert dist["p_ge5"] == pytest.approx(2 / 8)
    assert dist["p_ge6"] == pytest.approx(1 / 8)
    assert adaptive_allocation.hit_distribution([])["n"] == 0


def test_decision_serialises_for_a_report() -> None:
    payload = adaptive_allocation.allocate(_rankings(), total=6).as_dict()
    assert len(payload["numbers"]) == 6
    assert sum(payload["counts"].values()) == 6
    assert "reason" in payload
