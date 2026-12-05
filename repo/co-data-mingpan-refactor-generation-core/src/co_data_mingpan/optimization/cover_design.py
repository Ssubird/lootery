"""Greedy cover-design wheel (彩票"缩水") generator.

Given a pool of v numbers, generate a minimal set of k-element tickets that
covers every t-element subset of the pool.  In Chinese lottery websites this
is sold as "v 保 t" wheels — e.g. "选5 · 10保4" means: pick 10 numbers, the
generated tickets guarantee that any 4 of the 10 hit numbers appear together
on at least one ticket.

The exact optimum is the covering number C(v, k, t); we use the standard
greedy set-cover approximation (within ln(|universe|) of optimum, Schönheim
bound).  Bitmask-based, deterministic.
"""

from __future__ import annotations

from itertools import combinations
from typing import Sequence


def greedy_cover_tickets(
    pool: Sequence[int],
    *,
    k: int,
    t: int,
) -> list[tuple[int, ...]]:
    """Return greedy cover wheel: every t-subset of pool is contained in at
    least one returned k-ticket.

    Args:
        pool: candidate numbers (length v).  Must be unique.
        k: ticket size (== play size, e.g. 5).
        t: guarantee size (1 <= t <= k).  "v 保 t 中 t".

    Returns:
        list of tuples of length k, sorted ascending within each ticket.
        At least 1 ticket; at most C(v, k).
    """
    pool_sorted = tuple(sorted(set(int(n) for n in pool)))
    v = len(pool_sorted)
    if not (1 <= t <= k <= v):
        raise ValueError(f"need 1 <= t <= k <= v; got v={v}, k={k}, t={t}")

    if t == k:
        # Full fushi: every k-subset must be its own ticket.
        return [combo for combo in combinations(pool_sorted, k)]

    # Index pool -> bit position.  Use bitmask integers for fast set ops.
    universe_subsets = list(combinations(pool_sorted, t))
    subset_to_idx = {s: i for i, s in enumerate(universe_subsets)}
    n_universe = len(universe_subsets)

    candidates: list[tuple[tuple[int, ...], int]] = []
    for combo in combinations(pool_sorted, k):
        mask = 0
        for sub in combinations(combo, t):
            mask |= 1 << subset_to_idx[sub]
        candidates.append((combo, mask))

    full_mask = (1 << n_universe) - 1
    covered = 0
    tickets: list[tuple[int, ...]] = []
    # Use static counts; recompute popcount each round.  Acceptable for the
    # grids in stage57 (max C(15, 10) = 3003 candidates).
    active = candidates[:]
    while covered != full_mask:
        best_combo: tuple[int, ...] | None = None
        best_mask = 0
        best_gain = -1
        for combo, mask in active:
            gain = bin(mask & ~covered).count("1")
            if gain > best_gain:
                best_gain = gain
                best_combo = combo
                best_mask = mask
        assert best_combo is not None and best_gain > 0
        tickets.append(best_combo)
        covered |= best_mask
    return tickets


def cover_ticket_count(v: int, k: int, t: int) -> int:
    """Convenience: count tickets without exposing the list."""
    dummy = tuple(range(1, v + 1))
    return len(greedy_cover_tickets(dummy, k=k, t=t))
