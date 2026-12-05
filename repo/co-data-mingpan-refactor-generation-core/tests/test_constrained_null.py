from __future__ import annotations

from itertools import combinations
from math import comb
from time import perf_counter

import pytest

from co_data_mingpan.evaluation.constrained_null import ConstraintSpec, constrained_subset_count


def brute_count(spec: ConstraintSpec, forbidden: frozenset[int]) -> int:
    values = range(1, spec.universe_size + 1)
    return sum(
        1
        for chosen in combinations(values, spec.count)
        if not forbidden.intersection(chosen)
        and all(right - left >= spec.min_distance for left, right in zip(chosen, chosen[1:]))
    )


@pytest.mark.parametrize(
    ("spec", "forbidden"),
    (
        (ConstraintSpec(8, 2, 3), frozenset({4})),
        (ConstraintSpec(9, 3, 2), frozenset({1, 5, 9})),
        (ConstraintSpec(7, 2, 2), frozenset({1})),
        (ConstraintSpec(7, 2, 2), frozenset({7})),
    ),
)
def test_forbidden_dp_matches_brute_force(spec: ConstraintSpec, forbidden: frozenset[int]) -> None:
    assert constrained_subset_count(spec, forbidden) == brute_count(spec, forbidden)


def test_full_keno_forbidden_count_is_exact() -> None:
    spec = ConstraintSpec(universe_size=80, count=20, min_distance=1)
    assert constrained_subset_count(spec, frozenset({40})) == comb(79, 20)
    assert constrained_subset_count(spec, frozenset({1, 40, 80})) == comb(77, 20)


def test_impossible_constraint_returns_zero() -> None:
    spec = ConstraintSpec(universe_size=5, count=3, min_distance=3)
    assert constrained_subset_count(spec) == 0
    assert constrained_subset_count(spec, frozenset({3})) == 0


def test_forbidden_outside_universe_is_rejected() -> None:
    spec = ConstraintSpec(universe_size=10, count=2, min_distance=1)
    with pytest.raises(ValueError, match="outside universe"):
        constrained_subset_count(spec, frozenset({0, 11}))


def test_full_keno_dp_completes_within_budget() -> None:
    spec = ConstraintSpec(universe_size=80, count=20, min_distance=2)
    started = perf_counter()
    result = constrained_subset_count(spec, frozenset({1, 17, 40, 63, 80}))
    elapsed = perf_counter() - started

    assert result >= 0
    assert elapsed < 0.25
