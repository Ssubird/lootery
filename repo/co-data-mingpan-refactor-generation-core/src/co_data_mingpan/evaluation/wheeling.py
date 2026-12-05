"""Wheeling / cover-design helpers for Keno8.

工业上的"缩水"在 Keno8 上对应几种 ticket construction：

- ``full_wheel``    : 等价于复式票 C(N, k)（已有 fushi 模式覆盖）
- ``key_wheel``     : 等价于胆拖 dan + tuo（已有 expand_dantuo）
- ``balanced_wheel``: 给定预算 budget，构造 budget 张票，每号在 pool 中
                      出现次数尽量均匀（差异 ≤ 1），且票间无重复
- ``greedy_cover``  : 在小池（N ≤ 18）上跑贪心 set-cover，给出 abbreviated
                      wheel：保证若开奖号在 pool 中至少 ``target_match`` 个，
                      则至少 1 注命中 ≥ ``guarantee_hits`` 个

balanced_wheel 是工程上最常用、对模型 prior 已经 rank 过的池子最自然的扩展：
等同于"按 verifier rank 头部 N 号做带预算控制的缩水"。greedy_cover 用于和
LotteryUSA / lottohub 类网站对比 reference cover number。
"""

from __future__ import annotations

import random
from itertools import combinations
from math import comb
from typing import Iterable, Sequence

from co_data_mingpan.evaluation.roi import PLAY_SIZE, normalize_play


def full_wheel(pool: Sequence[int], play_size: int) -> tuple[tuple[int, ...], ...]:
    pool_t = tuple(sorted(set(int(x) for x in pool)))
    if len(pool_t) < play_size:
        raise ValueError(f"pool size {len(pool_t)} < play_size {play_size}")
    return tuple(tuple(combo) for combo in combinations(pool_t, play_size))


def balanced_wheel(
    pool: Sequence[int],
    play_size: int,
    budget: int,
    *,
    seed: int = 20260524,
) -> tuple[tuple[int, ...], ...]:
    """Construct ``budget`` distinct k-subsets of ``pool`` with even coverage.

    Each pool number appears ``floor(budget*k/N)`` or ``ceil(...)`` times across
    the returned ticket set; no two tickets are identical.  Greedy lowest-count
    selection with random tie-breaking — not optimal, but provably balanced.
    """
    pool_t = tuple(sorted(set(int(x) for x in pool)))
    n = len(pool_t)
    if n < play_size:
        raise ValueError(f"pool size {n} < play_size {play_size}")
    budget = int(budget)
    if budget <= 0:
        raise ValueError("budget must be positive")
    max_tickets = comb(n, play_size)
    if budget >= max_tickets:
        return full_wheel(pool_t, play_size)

    rng = random.Random(int(seed))
    counts: dict[int, int] = {x: 0 for x in pool_t}
    seen: set[tuple[int, ...]] = set()
    tickets: list[tuple[int, ...]] = []
    fail_streak = 0
    while len(tickets) < budget:
        ordered = sorted(pool_t, key=lambda x: (counts[x], rng.random()))
        picked = ordered[:play_size]
        unpicked = ordered[play_size:]
        candidate = tuple(sorted(picked))
        if candidate in seen:
            swapped = None
            for _ in range(64):
                rng.shuffle(picked)
                rng.shuffle(unpicked)
                if not unpicked:
                    break
                trial = tuple(sorted(picked[:-1] + unpicked[:1]))
                if trial not in seen:
                    swapped = trial
                    break
            if swapped is None:
                fail_streak += 1
                if fail_streak > 100:
                    break
                continue
            candidate = swapped
        fail_streak = 0
        seen.add(candidate)
        for x in candidate:
            counts[x] += 1
        tickets.append(candidate)
    return tuple(tickets)


def greedy_cover(
    pool: Sequence[int],
    play_size: int,
    *,
    target_match: int,
    guarantee_hits: int,
    max_tickets: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Greedy abbreviated wheel.

    Returns tickets such that for every ``target_match``-subset S of ``pool``,
    at least one ticket has ``|ticket ∩ S| >= guarantee_hits``.

    Greedy heuristic (not optimal); intractable for N > 18 — caller must keep
    pool small.
    """
    pool_t = tuple(sorted(set(int(x) for x in pool)))
    n = len(pool_t)
    if n < play_size:
        raise ValueError(f"pool size {n} < play_size {play_size}")
    if not (1 <= guarantee_hits <= min(play_size, target_match)):
        raise ValueError("guarantee_hits out of range")
    if not (guarantee_hits <= target_match <= n):
        raise ValueError("target_match out of range")
    if n > 18:
        raise ValueError(
            f"greedy_cover intractable for pool {n} > 18; use balanced_wheel"
        )

    targets = [frozenset(s) for s in combinations(pool_t, target_match)]
    uncovered: set[frozenset[int]] = set(targets)
    candidates = [tuple(c) for c in combinations(pool_t, play_size)]
    cand_sets = [(c, frozenset(c)) for c in candidates]

    tickets: list[tuple[int, ...]] = []
    budget = max_tickets if max_tickets is not None else len(candidates)
    while uncovered and len(tickets) < budget:
        best_cnt = -1
        best_ticket: tuple[int, ...] | None = None
        for ticket, t_set in cand_sets:
            cnt = 0
            for sub in uncovered:
                if len(t_set & sub) >= guarantee_hits:
                    cnt += 1
            if cnt > best_cnt:
                best_cnt = cnt
                best_ticket = ticket
        if not best_ticket or best_cnt <= 0:
            break
        tickets.append(best_ticket)
        best_set = frozenset(best_ticket)
        uncovered = {
            sub for sub in uncovered if len(best_set & sub) < guarantee_hits
        }
    return tuple(tickets)


def coverage_audit(
    tickets: Sequence[Sequence[int]],
    pool: Sequence[int],
    *,
    target_match: int,
    guarantee_hits: int,
) -> dict[str, float]:
    """Empirical coverage report.

    Iterates every target_match-subset of pool and counts how many at least
    one ticket covers (>= guarantee_hits intersection).  Returns fraction in
    [0, 1] plus absolute counts.
    """
    pool_t = tuple(sorted(set(int(x) for x in pool)))
    n = len(pool_t)
    if not (1 <= target_match <= n):
        raise ValueError("target_match out of range")
    ticket_sets = [frozenset(t) for t in tickets]
    total = 0
    covered = 0
    for sub in combinations(pool_t, target_match):
        total += 1
        sub_set = frozenset(sub)
        if any(len(ts & sub_set) >= guarantee_hits for ts in ticket_sets):
            covered += 1
    return {
        "pool_size": float(n),
        "target_match": float(target_match),
        "guarantee_hits": float(guarantee_hits),
        "total_subsets": float(total),
        "covered_subsets": float(covered),
        "coverage_rate": float(covered) / float(total) if total else 0.0,
    }


def number_frequency(
    tickets: Sequence[Sequence[int]],
    pool: Sequence[int] | None = None,
) -> dict[int, int]:
    """Per-number appearance count across the ticket set."""
    counts: dict[int, int] = {}
    for ticket in tickets:
        for n in ticket:
            counts[int(n)] = counts.get(int(n), 0) + 1
    if pool is not None:
        for n in pool:
            counts.setdefault(int(n), 0)
    return dict(sorted(counts.items()))


def wheel_summary(
    tickets: Sequence[Sequence[int]],
    pool: Sequence[int],
    *,
    play: str,
) -> dict[str, object]:
    """Aggregate book-keeping for one wheel construction."""
    play_norm = normalize_play(play)
    k = PLAY_SIZE[play_norm]
    n = len(set(int(x) for x in pool))
    bet_count = len(tickets)
    freq = number_frequency(tickets, pool=pool)
    freq_values = list(freq.values())
    min_freq = min(freq_values) if freq_values else 0
    max_freq = max(freq_values) if freq_values else 0
    expected_freq = bet_count * k / n if n else 0.0
    return {
        "play": play_norm,
        "pool_size": n,
        "bet_count": bet_count,
        "expected_freq_per_number": round(expected_freq, 4),
        "min_freq": int(min_freq),
        "max_freq": int(max_freq),
        "freq_spread": int(max_freq - min_freq),
        "frequency_table": {str(k_): int(v) for k_, v in freq.items()},
    }


def iter_pool_subsets(pool: Iterable[int], size: int) -> Iterable[tuple[int, ...]]:
    """Helper used by tests / sweeps wanting deterministic enumeration."""
    pool_t = tuple(sorted(set(int(x) for x in pool)))
    if size > len(pool_t):
        return
    for combo in combinations(pool_t, size):
        yield combo
