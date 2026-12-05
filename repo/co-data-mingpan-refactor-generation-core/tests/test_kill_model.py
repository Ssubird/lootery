"""Kill model: it must exclude deterministically and ship its own measured verdict.

The model exists because exclusion is a legitimate cost-control tool. It must never
present itself as an accuracy tool, so ``reliability()`` is part of every decision and
the measured verdict is ``no_measurable_kill_edge``.
"""

from __future__ import annotations

import pytest

from co_data_mingpan.prediction import kill_model


def _history(n: int = 200) -> list[tuple[int, ...]]:
    return [tuple(sorted(((index * 3 + offset) % 80) + 1 for offset in range(20))) for index in range(n)]


def test_returns_exactly_kill_numbers() -> None:
    decision = kill_model.select_kill(_history(), kill=6)
    assert len(decision.numbers) == 6
    assert len(set(decision.numbers)) == 6


def test_pool_restriction_keeps_kills_inside_the_pool() -> None:
    pool = list(range(1, 17))
    decision = kill_model.select_kill(_history(), pool=pool, kill=6, kill_only_in_pool=True)
    assert set(decision.numbers) <= set(pool)
    assert len(decision.numbers) == 6


def test_without_pool_restriction_kills_can_come_from_anywhere() -> None:
    pool = list(range(1, 17))
    decision = kill_model.select_kill(_history(), pool=pool, kill=6)
    assert set(decision.numbers) <= set(range(1, 81))


def test_deterministic() -> None:
    first = kill_model.select_kill(_history(), kill=6)
    second = kill_model.select_kill(_history(), kill=6)
    assert first.numbers == second.numbers


def test_scores_and_signals_are_reported_for_every_kill() -> None:
    decision = kill_model.select_kill(_history(), kill=6)
    for number in decision.numbers:
        assert number in decision.scores
        assert set(decision.signals[number]) == {"hot", "overdue", "repeat", "left_tail"}


def test_hot_numbers_are_more_killable() -> None:
    history = [(1, 2, 3)] * 40 + [tuple(range(4, 24))] * 20
    signals = kill_model.signal_map(history)
    assert signals[1]["hot"] > signals[40]["hot"]


def test_repeat_flag_marks_the_previous_draw() -> None:
    history = [(7, 8, 9)]
    signals = kill_model.signal_map(history)
    assert signals[7]["repeat"] == 1.0
    assert signals[10]["repeat"] == 0.0


def test_reliability_states_the_measured_verdict() -> None:
    rel = kill_model.reliability()
    assert rel["verdict"] == "no_measurable_kill_edge"
    assert rel["periods"] == kill_model.MEASURED_PERIODS
    assert rel["best_z"] == kill_model.MEASURED_BEST_Z
    assert rel["best_corrected_p"] >= 0.99
    assert "cost control" in rel["note"]


def test_every_measured_signal_is_within_noise() -> None:
    for name, z in kill_model.MEASURED_SIGNAL_Z.items():
        assert abs(z) < 2.0, (name, z)


def test_decision_carries_reliability() -> None:
    decision = kill_model.select_kill(_history(), kill=6)
    assert decision.reliability["verdict"] == "no_measurable_kill_edge"


def test_kill_null_matches_the_hypergeometric_law() -> None:
    assert kill_model.kill_null_hits(6) == pytest.approx(1.5)
    assert kill_model.kill_null_hits(10) == pytest.approx(2.5)


def test_validation() -> None:
    with pytest.raises(ValueError):
        kill_model.select_kill(_history(), kill=0)
    with pytest.raises(ValueError):
        kill_model.select_kill(_history(), kill=80)


def test_scaled_handles_a_constant_map() -> None:
    assert kill_model.scaled({1: 5.0, 2: 5.0}) == {1: 0.0, 2: 0.0}
    assert kill_model.scaled({}) == {}


def test_decision_serialises_for_the_report() -> None:
    payload = kill_model.select_kill(_history(), kill=6).as_dict()
    assert len(payload["numbers"]) == 6
    assert "reliability" in payload
    assert "reason" in payload
