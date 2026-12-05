#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core model for expanded Bayesian-attention kernel search."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True


import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from statistics import mean
from typing import Any, Mapping, Sequence

import experiment_playtype_profit as profit
import experiment_route_fusion_optimizer as base


NUMBERS = tuple(range(1, 81))
PICK_SIZE = 5
NOTE_BUDGET = 10
KERNELS = {
    "near1": {-1: 0.38, 0: 1.0, 1: 0.38},
    "near2": {-2: 0.18, -1: 0.36, 0: 1.0, 1: 0.36, 2: 0.18},
    "halo2": {-2: 0.32, -1: 0.46, 0: 0.72, 1: 0.46, 2: 0.32},
    "up": {0: 0.82, 1: 0.56, 2: 0.28},
    "down": {-2: 0.28, -1: 0.56, 0: 0.82},
}


@dataclass(frozen=True)
class Config:
    name: str
    window: int
    depth: int
    kernel: str
    alpha: float
    support: float
    attention: float
    cold_mode: str
    tail: float
    zone_limit: int | None


@dataclass
class State:
    data: Mapping[str, Any]
    periods: list[str]
    sources: Mapping[str, profit.RankGetter]
    raw_cache: dict[tuple[int, int, int], dict[str, float]]
    pair_cache: dict[tuple[int, int], dict[int, Counter[int]]]
    cold_cache: dict[int, list[int]]


def build_configs() -> list[Config]:
    rows: list[Config] = []
    for window in (40, 80, 100):
        for depth in (8, 12, 16):
            for kernel in KERNELS:
                for alpha in (0.7, 1.15):
                    for support in (0.0, 0.18):
                        for attention in (0.0, 0.28):
                            for cold_mode in ("none", "front", "mid", "hybrid"):
                                for tail in (0.0, 0.12):
                                    rows.append(config_row(window, depth, kernel, alpha, support, attention, cold_mode, tail))
    return rows


def config_row(window: int, depth: int, kernel: str, alpha: float, support: float, attention: float, cold_mode: str, tail: float) -> Config:
    name = f"w{window}_d{depth}_{kernel}_a{alpha}_s{support}_att{attention}_{cold_mode}_t{tail}"
    return Config(name, window, depth, kernel, alpha, support, attention, cold_mode, tail, None)


def make_state() -> State:
    data = base.load_data(base.STAGE2_ROOT)
    periods = base.aligned_periods(data, base.build_sources())
    return State(data, periods, profit.build_sources(), {}, {}, {})


def source_family(name: str) -> str:
    if name.startswith("local_"):
        return "local"
    if name.startswith("pool_"):
        return "pool"
    return "codex"


def reward(number: int, actual: set[int]) -> float:
    if number in actual:
        return 1.0
    if any(number + offset in actual for offset in (-1, 1)):
        return 0.35
    if any(number + offset in actual for offset in (-2, 2)):
        return 0.18
    return 0.0


def raw_expert_scores(state: State, index: int, cfg: Config) -> dict[str, float]:
    key = (index, cfg.window, cfg.depth)
    if key not in state.raw_cache:
        state.raw_cache[key] = compute_raw_scores(state, index, cfg)
    return state.raw_cache[key]


def compute_raw_scores(state: State, index: int, cfg: Config) -> dict[str, float]:
    scores: dict[str, float] = {}
    for name, getter in state.sources.items():
        total = trials = 0.0
        for period in state.periods[index - cfg.window:index]:
            actual = base.actual_set(state.data, period)
            numbers = getter(base.period_row(state.data, period))[:cfg.depth]
            total += sum(reward(number, actual) for number in numbers)
            trials += len(numbers)
        scores[name] = total / max(1.0, trials)
    return scores


def expert_weights(state: State, index: int, cfg: Config) -> dict[str, float]:
    raw = raw_expert_scores(state, index, cfg)
    center = mean(raw.values())
    logits = {name: cfg.alpha * (value - center) + family_prior(name) for name, value in raw.items()}
    scale = max(logits.values())
    weights = {name: math.exp(value - scale) for name, value in logits.items()}
    total = sum(weights.values())
    return {name: len(weights) * value / total for name, value in weights.items()}


def family_prior(name: str) -> float:
    return {"codex": 0.12, "local": 0.0, "pool": -0.06}[source_family(name)]


def period_source_lists(state: State, index: int, depth: int) -> dict[str, list[int]]:
    row = base.period_row(state.data, state.periods[index])
    return {name: getter(row)[:depth] for name, getter in state.sources.items()}


def base_scores(source_lists: Mapping[str, Sequence[int]], weights: Mapping[str, float], cfg: Config) -> dict[int, float]:
    scores: dict[int, float] = defaultdict(float)
    support: Counter[int] = Counter()
    for name, numbers in source_lists.items():
        add_source(scores, support, numbers, weights[name], cfg)
    for number, count in support.items():
        scores[number] += cfg.support * math.log1p(count)
    return dict(scores)


def add_source(scores: dict[int, float], support: Counter[int], numbers: Sequence[int], weight: float, cfg: Config) -> None:
    for rank, number in enumerate(numbers):
        rank_weight = (len(numbers) - rank) / max(1, len(numbers))
        support[int(number)] += 1
        for offset, kernel_weight in KERNELS[cfg.kernel].items():
            candidate = int(number) + offset
            if candidate in NUMBERS:
                scores[candidate] += weight * rank_weight * kernel_weight


def pair_counts(state: State, index: int, window: int) -> dict[int, Counter[int]]:
    key = (index, window)
    if key not in state.pair_cache:
        state.pair_cache[key] = compute_pair_counts(state, index, window)
    return state.pair_cache[key]


def compute_pair_counts(state: State, index: int, window: int) -> dict[int, Counter[int]]:
    pairs: dict[int, Counter[int]] = {number: Counter() for number in NUMBERS}
    for period in state.periods[index - window:index]:
        actual = sorted(base.actual_set(state.data, period))
        for first in actual:
            pairs[first].update(number for number in actual if number != first)
    return pairs


def add_attention(state: State, index: int, cfg: Config, scores: dict[int, float]) -> None:
    if cfg.attention <= 0:
        return
    ranked = sorted(scores, key=lambda number: (-scores[number], number))[:8]
    pairs = pair_counts(state, index, cfg.window)
    for seed in ranked:
        seed_scale = scores[seed] / max(1.0, scores[ranked[0]])
        add_pair_lift(scores, pairs.get(seed, {}), seed_scale, cfg)


def add_pair_lift(scores: dict[int, float], pairs: Mapping[int, int], seed_scale: float, cfg: Config) -> None:
    for number, count in pairs.items():
        if number not in NUMBERS:
            raise ValueError(f"pair lift number out of Keno8 range: {number}")
        lift = count / cfg.window - 0.24
        if lift > 0:
            scores[number] = scores.get(number, 0.0) + cfg.attention * seed_scale * lift


def cold_rank(state: State, index: int) -> list[int]:
    if index not in state.cold_cache:
        state.cold_cache[index] = compute_cold_rank(state, index)
    return state.cold_cache[index]


def compute_cold_rank(state: State, index: int) -> list[int]:
    counts = Counter()
    for period in state.periods[max(0, index - 50):index]:
        counts.update(base.actual_set(state.data, period))
    return sorted(NUMBERS, key=lambda number: (counts[number], number))


def add_cold(scores: dict[int, float], ranked: Sequence[int], cfg: Config) -> None:
    bands = {"front": (1,), "mid": (27,), "hybrid": (1, 27, 76)}.get(cfg.cold_mode, ())
    for start in bands:
        for rank, number in enumerate(ranked[start - 1:start + 4]):
            scores[number] = scores.get(number, 0.0) + 0.16 * (5 - rank)


def add_tail(scores: dict[int, float], cfg: Config) -> None:
    if cfg.tail <= 0:
        return
    tail_scores: Counter[int] = Counter()
    for number, value in scores.items():
        tail_scores[number % 10] += value
    top = max(tail_scores.values())
    for number in NUMBERS:
        scores[number] = scores.get(number, 0.0) + cfg.tail * tail_scores[number % 10] / top


def ranked_from_sources(state: State, index: int, cfg: Config, source_lists: Mapping[str, Sequence[int]]) -> list[int]:
    weights = expert_weights(state, index, cfg)
    scores = base_scores(source_lists, weights, cfg)
    add_attention(state, index, cfg, scores)
    add_cold(scores, cold_rank(state, index), cfg)
    add_tail(scores, cfg)
    return sorted(NUMBERS, key=lambda number: (-scores.get(number, 0.0), number))


def ranked_numbers(state: State, index: int, cfg: Config) -> list[int]:
    source_lists = period_source_lists(state, index, cfg.depth)
    return ranked_from_sources(state, index, cfg, source_lists)


def expanded_dantuo(ranked: Sequence[int]) -> list[list[int]]:
    dan = list(ranked[:2])
    tuo = list(ranked[2:7])
    return [dan + list(combo) for combo in itertools.combinations(tuo, 3)]


def evaluate_config(state: State, cfg: Config) -> dict[str, Any]:
    hits5: list[int] = []
    hits10: list[int] = []
    pack_best: list[int] = []
    pack_payouts: list[float] = []
    for index in range(max(cfg.window, 50), len(state.periods)):
        ranked = ranked_numbers(state, index, cfg)
        actual = base.actual_set(state.data, state.periods[index])
        hits5.append(len(set(ranked[:5]) & actual))
        hits10.append(len(set(ranked[:10]) & actual))
        best, payout = pack_result(expanded_dantuo(ranked), actual)
        pack_best.append(best)
        pack_payouts.append(payout)
    return {"config": asdict(cfg), "pick5": play_metric(5, hits5), "pick10": play_metric(10, hits10), "dantuo20": pack_metric(pack_best, pack_payouts)}


def pack_result(tickets: Sequence[Sequence[int]], actual: set[int]) -> tuple[int, float]:
    hits = [len(set(ticket) & actual) for ticket in tickets]
    payout = sum(profit.PAYOUTS[PICK_SIZE].get(hit, 0.0) for hit in hits)
    return max(hits), payout


def play_metric(playtype: int, hits: Sequence[int]) -> dict[str, Any]:
    payouts = [profit.PAYOUTS[playtype].get(hit, 0.0) for hit in hits]
    cost = profit.NOTE_COST * len(hits)
    return common_metric(playtype, hits, payouts, cost)


def pack_metric(hits: Sequence[int], payouts: Sequence[float]) -> dict[str, Any]:
    cost = profit.NOTE_COST * NOTE_BUDGET * len(hits)
    return common_metric(PICK_SIZE, hits, payouts, cost)


def common_metric(playtype: int, hits: Sequence[int], payouts: Sequence[float], cost: float) -> dict[str, Any]:
    payout = sum(payouts)
    return {
        "n": len(hits), "avg": round(mean(hits), 4), "full": sum(hit == playtype for hit in hits),
        "ge3": sum(hit >= 3 for hit in hits), "ge4": sum(hit >= 4 for hit in hits),
        "ge5": sum(hit >= 5 for hit in hits), "payout": round(payout, 2),
        "cost": round(cost, 2), "net": round(payout - cost, 2),
        "roi": round(payout / cost, 4), "exact": {hit: hits.count(hit) for hit in range(playtype + 1)},
    }
