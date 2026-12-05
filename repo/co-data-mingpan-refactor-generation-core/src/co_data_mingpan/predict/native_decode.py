"""Native decode layer with diverse portfolio selection and isotonic calibration.

Two pure, side-effect-free pieces of the unified Path B model's decision layer:

* ``fit_isotonic`` — the calibration head. Maps raw pairwise scores to a monotone
  P(ticket hit>=4). Uses the production walk-forward isotonic
  (ECE 0.11 -> 0.0037). Path B B3 measured walk-forward OOS ECE 0.0021 for this head.
* ``decode_portfolio`` — the constrained decoder. Greedy top-k under a Jaccard<0.6
  diversity constraint. Threshold-free: B2 validated the plain diverse
  decoder (``main5_plain``); the old ``score*0.3`` cut is an unvalidated heuristic
  and is deliberately not reproduced here.

The DBSCAN negative gate is intentionally NOT applied as a positive-selection
mask: B2 showed a hard mask changed 68/180 portfolios and mis-killed 2 winning tickets
(net point estimate negative). It remains a parallel shadow and does not enter the production hero.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression

MAX_PAIRWISE_JACCARD = 0.6
MAIN_TICKETS = 5
EXPLORATION_TICKETS = 2


def fit_isotonic(train_scores: Sequence[float], train_hit4: Sequence[float]) -> IsotonicRegression:
    """Fit the monotone calibration head on (raw score, 1{hits>=4}) pairs."""
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(np.asarray(train_scores, dtype=np.float64), np.asarray(train_hit4, dtype=np.float64))
    return iso


def _jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = {int(x) for x in a}, {int(x) for x in b}
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def _select_diverse(
    order: Sequence[int],
    tickets: Sequence[Sequence[int]],
    anchors: Sequence[int],
    *,
    k: int,
    max_jaccard: float,
) -> list[int]:
    """Greedy pick up to ``k`` indices from ``order`` whose Jaccard vs every already-kept
    ticket (``anchors`` + picks) stays <= ``max_jaccard``. Near/exact duplicates are excluded."""
    kept: list[int] = list(anchors)
    chosen: list[int] = []
    for i in order:
        if i in kept:
            continue
        if all(_jaccard(tickets[i], tickets[j]) <= max_jaccard for j in kept):
            chosen.append(int(i))
            kept.append(int(i))
        if len(chosen) >= k:
            break
    return chosen


def decode_portfolio(
    scores: np.ndarray,
    tickets: Sequence[Sequence[int]],
    *,
    main_k: int = MAIN_TICKETS,
    exploration_k: int = EXPLORATION_TICKETS,
    max_jaccard: float = MAX_PAIRWISE_JACCARD,
) -> dict[str, list[int]]:
    """One-pass constrained decode: diverse main top-k, then diverse exploration disjoint from main.

    Returns candidate-pool indices: ``{"main": [...], "exploration": [...]}``.
    """
    order = [int(i) for i in np.argsort(-np.asarray(scores, dtype=np.float64))]
    main = _select_diverse(order, tickets, [], k=main_k, max_jaccard=max_jaccard)
    exploration = _select_diverse(order, tickets, main, k=exploration_k, max_jaccard=max_jaccard)
    return {"main": main, "exploration": exploration}
