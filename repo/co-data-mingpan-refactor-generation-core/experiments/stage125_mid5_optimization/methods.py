"""Selection methods for Stage125 mid5 lift test.

Each method takes the chronological history up to (and excluding) period t and
returns a 5-number pick for period t. No look-ahead: only draws strictly before
the target index are visible.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Callable, Sequence

PICK = 5
WINDOW = 20
MIN_NUM = 1
MAX_NUM = 80
NEIGHBOR_OFFSETS = (-1, 1)

# A history slice element is the list of 20 drawn numbers for one past period,
# ordered oldest -> newest (index 0 = earliest, last = most recent past period).
DrawHistory = Sequence[Sequence[int]]
Method = Callable[[DrawHistory, random.Random], list[int]]


def _topk_by_count(counter: Counter, k: int, *, reverse: bool) -> list[int]:
    """Deterministic top-k by count; ties broken by ascending number."""
    ordered = sorted(counter.items(), key=lambda kv: (-kv[1] if reverse else kv[1], kv[0]))
    return sorted(num for num, _ in ordered[:k])


def random_uniform(history: DrawHistory, rng: random.Random) -> list[int]:
    return sorted(rng.sample(range(MIN_NUM, MAX_NUM + 1), PICK))


def _window_counter(history: DrawHistory, window: int) -> Counter:
    counter: Counter = Counter()
    for draw in history[-window:]:
        counter.update(draw)
    return counter


def hot_window20(history: DrawHistory, rng: random.Random) -> list[int]:
    counter = _window_counter(history, WINDOW)
    return _topk_by_count(counter, PICK, reverse=True)


def cold_window20(history: DrawHistory, rng: random.Random) -> list[int]:
    counter = Counter({n: 0 for n in range(MIN_NUM, MAX_NUM + 1)})
    counter.update(_window_counter(history, WINDOW))
    return _topk_by_count(counter, PICK, reverse=False)


def gap_overdue(history: DrawHistory, rng: random.Random) -> list[int]:
    """5 numbers with the longest gap since last appearance (most overdue)."""
    last_seen: dict[int, int] = {}
    for idx, draw in enumerate(history):
        for num in draw:
            last_seen[num] = idx
    horizon = len(history)
    gaps = {n: horizon - last_seen.get(n, -1) for n in range(MIN_NUM, MAX_NUM + 1)}
    ordered = sorted(gaps.items(), key=lambda kv: (-kv[1], kv[0]))
    return sorted(num for num, _ in ordered[:PICK])


def last_draw_carry(history: DrawHistory, rng: random.Random) -> list[int]:
    """Among last draw's numbers, the 5 most frequent over the recent window."""
    last_draw = history[-1]
    counter = _window_counter(history, WINDOW)
    pool = {n: counter.get(n, 0) for n in last_draw}
    ordered = sorted(pool.items(), key=lambda kv: (-kv[1], kv[0]))
    return sorted(num for num, _ in ordered[:PICK])


def neighbor_pm1(history: DrawHistory, rng: random.Random) -> list[int]:
    """Neighbors (+-1) of last draw's numbers, top 5 by recent-window frequency."""
    last_draw = set(history[-1])
    neighbors: set[int] = set()
    for num in last_draw:
        for off in NEIGHBOR_OFFSETS:
            cand = num + off
            if MIN_NUM <= cand <= MAX_NUM:
                neighbors.add(cand)
    counter = _window_counter(history, WINDOW)
    pool = {n: counter.get(n, 0) for n in neighbors}
    ordered = sorted(pool.items(), key=lambda kv: (-kv[1], kv[0]))
    return sorted(num for num, _ in ordered[:PICK])


METHODS: dict[str, Method] = {
    "random_uniform": random_uniform,
    "hot_window20": hot_window20,
    "cold_window20": cold_window20,
    "gap_overdue": gap_overdue,
    "last_draw_carry": last_draw_carry,
    "neighbor_pm1": neighbor_pm1,
}
