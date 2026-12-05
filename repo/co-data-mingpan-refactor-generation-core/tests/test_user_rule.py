"""Tests for the operator's own rule: 融合线 + 冷号 + 残差线 + 补足."""

from __future__ import annotations

import pytest

from co_data_mingpan.prediction import user_rule


def _history(pattern: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    return pattern


def test_cold_ranking_puts_the_longest_absence_first() -> None:
    # 1 appeared most recently, 3 not at all -> 3 is the coldest
    history = _history([(3,), (2,), (1, 2), (1,)])
    cold = user_rule.cold_ranking(history)
    assert cold[0] in (3, 4, 5)          # never-seen numbers tie for coldest
    assert cold.index(1) > cold.index(2)  # 1 seen most recently -> warmer


def test_cold_ranking_is_deterministic_and_complete() -> None:
    history = [(1, 2, 3), (4, 5, 6), (1, 7, 8)]
    first = user_rule.cold_ranking(history)
    second = user_rule.cold_ranking(history)
    assert first == second
    assert set(first) == set(range(1, 81))


def test_cold_ranking_ties_break_on_the_number() -> None:
    cold = user_rule.cold_ranking([])
    assert cold == tuple(range(1, 81))


def test_select_respects_the_split() -> None:
    fusion = tuple(range(1, 81))
    residual = tuple(range(80, 0, -1))
    picks = user_rule.select_user_rule(
        fusion_ranking=fusion,
        residual_ranking=residual,
        history=[],
        total=6,
        split={"fusion": 3, "cold": 2, "residual": 1},
    )
    assert len(picks) == 6
    assert len(set(picks)) == 6
    # the three fusion picks must be the fusion leaders
    assert {1, 2, 3} <= set(picks)


def test_select_fills_the_remainder_when_the_split_is_short() -> None:
    picks = user_rule.select_user_rule(
        fusion_ranking=tuple(range(1, 81)),
        residual_ranking=tuple(range(80, 0, -1)),
        history=[],
        total=6,
        split={"fusion": 2},
    )
    assert len(picks) == 6
    assert len(set(picks)) == 6


def test_select_with_random_fill_is_reproducible_by_seed() -> None:
    kwargs = dict(
        fusion_ranking=tuple(range(1, 81)),
        residual_ranking=tuple(range(80, 0, -1)),
        history=[],
        total=6,
        split={"fusion": 1},
    )
    first = user_rule.select_user_rule(**kwargs, fill_seed=7)
    second = user_rule.select_user_rule(**kwargs, fill_seed=7)
    different = user_rule.select_user_rule(**kwargs, fill_seed=99)
    assert first == second
    assert first != different


def test_select_output_is_sorted() -> None:
    picks = user_rule.select_user_rule(
        fusion_ranking=tuple(range(80, 0, -1)),
        residual_ranking=tuple(range(1, 81)),
        history=[],
    )
    assert list(picks) == sorted(picks)


def test_select_does_not_duplicate_across_sources() -> None:
    same = tuple(range(1, 81))
    picks = user_rule.select_user_rule(
        fusion_ranking=same,
        residual_ranking=same,
        history=[],
        total=6,
        split={"fusion": 3, "cold": 2, "residual": 1},
    )
    assert len(set(picks)) == 6


def test_split_larger_than_total_is_rejected() -> None:
    with pytest.raises(ValueError):
        user_rule.select_user_rule(
            fusion_ranking=tuple(range(1, 81)),
            residual_ranking=tuple(range(1, 81)),
            history=[],
            total=3,
            split={"fusion": 2, "cold": 2},
        )


def test_describe_split_reports_the_fill_slot() -> None:
    described = user_rule.describe_split(6, {"fusion": 3, "cold": 2, "residual": 1})
    assert described == {"total": 6, "fusion": 3, "cold": 2, "residual": 1, "fill": 0}
    wider = user_rule.describe_split(6, {"fusion": 2, "cold": 2})
    assert wider["fill"] == 2
