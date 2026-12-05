"""Tests for co_data_mingpan.predict.native_decode — the pure Path B decision layer.

Pins the two side-effect-free pieces: the isotonic calibration head (monotone + clip)
and the Jaccard<0.6 constrained portfolio decoder (diverse main, disjoint exploration).
"""
from __future__ import annotations

import numpy as np
import pytest

from co_data_mingpan.predict import native_decode as nd

# Six fixed tickets: t0/t1 are near-duplicates (Jaccard 0.667 > 0.6); t2..t5 spread out.
_TICKETS = [
    [1, 2, 3, 4, 5],     # 0
    [1, 2, 3, 4, 6],     # 1  vs t0: 4/6 = 0.667 > 0.6
    [10, 11, 12, 13, 14],  # 2  disjoint from t0
    [20, 21, 22, 23, 24],  # 3  disjoint
    [1, 2, 30, 31, 32],  # 4  vs t0: 2/8 = 0.25
    [10, 11, 12, 13, 15],  # 5  vs t2: 4/6 = 0.667 > 0.6
]
_SCORES = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])  # descending => order 0,1,2,3,4,5


def test_jaccard_identical_disjoint_partial_empty() -> None:
    assert nd._jaccard([1, 2, 3], [1, 2, 3]) == 1.0
    assert nd._jaccard([1, 2, 3], [4, 5, 6]) == 0.0
    assert nd._jaccard([1, 2, 3], [2, 3, 4]) == pytest.approx(0.5)  # 2 / 4
    assert nd._jaccard([], []) == 0.0


def test_fit_isotonic_is_monotone_and_bounded() -> None:
    xs = list(range(10))
    ys = [0, 0, 0, 1, 0, 1, 1, 1, 1, 1]  # noisy but increasing trend
    iso = nd.fit_isotonic(xs, ys)
    grid = np.linspace(0, 9, 50)
    preds = iso.predict(grid)
    assert np.all(np.diff(preds) >= -1e-9)          # non-decreasing
    assert preds.min() >= -1e-9 and preds.max() <= 1 + 1e-9  # labels in {0,1}


def test_fit_isotonic_clips_out_of_bounds() -> None:
    iso = nd.fit_isotonic([0, 1, 2, 3], [0, 0, 1, 1])
    assert iso.predict([-100.0])[0] == pytest.approx(iso.predict([0.0])[0])
    assert iso.predict([100.0])[0] == pytest.approx(iso.predict([3.0])[0])


def test_select_diverse_no_anchors() -> None:
    order = [0, 1, 2, 3, 4, 5]
    chosen = nd._select_diverse(order, _TICKETS, [], k=2, max_jaccard=0.6)
    assert chosen == [0, 2]  # 1 skipped (0.667 vs t0)


def test_select_diverse_excludes_anchors() -> None:
    order = [0, 1, 2, 3, 4, 5]
    chosen = nd._select_diverse(order, _TICKETS, [0], k=2, max_jaccard=0.6)
    assert chosen == [2, 3]  # anchor 0 excluded, 1 skipped


def test_decode_portfolio_counts_disjoint_and_diverse() -> None:
    out = nd.decode_portfolio(_SCORES, _TICKETS, main_k=3, exploration_k=2, max_jaccard=0.6)
    assert out["main"] == [0, 2, 3]
    assert out["exploration"] == [4]
    assert set(out["main"]).isdisjoint(out["exploration"])
    keep = out["main"] + out["exploration"]
    for a in range(len(keep)):
        for b in range(a + 1, len(keep)):
            assert nd._jaccard(_TICKETS[keep[a]], _TICKETS[keep[b]]) <= 0.6
