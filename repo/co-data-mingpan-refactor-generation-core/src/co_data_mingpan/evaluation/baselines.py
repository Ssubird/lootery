"""Leak-free Keno8 baseline rankers.

These baselines deliberately use only draws earlier than the target period.  They
are meant to be boring but strong enough to catch overfit LotteryGPT/R1 ideas.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import random
from typing import Callable, Iterable, Mapping, Protocol, Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.data.repositories import Draw
from co_data_mingpan.sources.models import NumberSource

ALL_NUMBERS: tuple[int, ...] = tuple(range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1))
DEFAULT_WINDOWS: tuple[int, ...] = (16, 32, 64)


class Ranker(Protocol):
    def __call__(self, train_draws: Sequence[Draw], target_period: str) -> tuple[int, ...]: ...


@dataclass(frozen=True)
class BaselineConfig:
    windows: tuple[int, ...] = DEFAULT_WINDOWS
    random_seed: int = 20260513
    hot_cold_blend_hot_weight: float = 0.55


def stable_seed(*parts: object) -> int:
    """Return a deterministic 32-bit seed from arbitrary text-ish parts."""
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def recent_draws(draws: Sequence[Draw], window: int | None) -> list[Draw]:
    if window is None or window <= 0 or window >= len(draws):
        return list(draws)
    return list(draws[-window:])


def frequency_scores(draws: Sequence[Draw], window: int | None = None) -> dict[int, float]:
    rows = recent_draws(draws, window)
    counter: Counter[int] = Counter()
    for draw in rows:
        counter.update(draw.numbers)
    return {number: float(counter.get(number, 0)) for number in ALL_NUMBERS}


def exponentially_weighted_scores(draws: Sequence[Draw], half_life: float = 20.0) -> dict[int, float]:
    """Score numbers by recent occurrence with exponential decay."""
    scores = {number: 0.0 for number in ALL_NUMBERS}
    if not draws:
        return scores
    decay = math.log(2.0) / max(half_life, 1.0)
    last_index = len(draws) - 1
    for index, draw in enumerate(draws):
        weight = math.exp(-decay * (last_index - index))
        for number in draw.numbers:
            scores[number] += weight
    return scores


def omission_scores(draws: Sequence[Draw]) -> dict[int, float]:
    """Higher score means the number has been missing for longer."""
    last_seen = {number: -1 for number in ALL_NUMBERS}
    for index, draw in enumerate(draws):
        for number in draw.numbers:
            last_seen[number] = index
    tail = len(draws)
    return {number: float(tail - last_seen[number]) for number in ALL_NUMBERS}


def zone_balance_prior(zone_size: int = 10) -> dict[int, float]:
    """A deterministic prior that alternates zones rather than clustering."""
    # Within each zone prefer the middle first, then expand outward. This is only
    # a tie-breaker; it should not dominate frequency/omission signals.
    scores: dict[int, float] = {}
    for number in ALL_NUMBERS:
        zone_start = ((number - 1) // zone_size) * zone_size + 1
        midpoint = zone_start + (zone_size - 1) / 2.0
        scores[number] = 1.0 / (1.0 + abs(number - midpoint))
    return scores


def rank_from_scores(scores: Mapping[int, float], descending: bool = True) -> tuple[int, ...]:
    sign = -1.0 if descending else 1.0
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (sign * float(scores.get(number, 0.0)), number)))


def rank_hot(train_draws: Sequence[Draw], target_period: str, window: int = 32) -> tuple[int, ...]:
    return rank_from_scores(frequency_scores(train_draws, window), descending=True)


def rank_cold(train_draws: Sequence[Draw], target_period: str, window: int = 32) -> tuple[int, ...]:
    return rank_from_scores(frequency_scores(train_draws, window), descending=False)


def rank_omission(train_draws: Sequence[Draw], target_period: str) -> tuple[int, ...]:
    return rank_from_scores(omission_scores(train_draws), descending=True)


def rank_recent_decay(train_draws: Sequence[Draw], target_period: str, half_life: float = 20.0) -> tuple[int, ...]:
    return rank_from_scores(exponentially_weighted_scores(train_draws, half_life), descending=True)


def rank_random(train_draws: Sequence[Draw], target_period: str, seed: int = 20260513) -> tuple[int, ...]:
    rng = random.Random(stable_seed("random_baseline", target_period, seed))
    values = list(ALL_NUMBERS)
    rng.shuffle(values)
    return tuple(values)


def rank_hot_cold_blend(
    train_draws: Sequence[Draw],
    target_period: str,
    window: int = 32,
    hot_weight: float = 0.55,
) -> tuple[int, ...]:
    hot = frequency_scores(train_draws, window)
    cold_gap = omission_scores(train_draws)
    prior = zone_balance_prior()
    hot_max = max(hot.values()) or 1.0
    gap_max = max(cold_gap.values()) or 1.0
    scores = {
        number: hot_weight * hot[number] / hot_max
        + (1.0 - hot_weight) * cold_gap[number] / gap_max
        + 0.03 * prior[number]
        for number in ALL_NUMBERS
    }
    return rank_from_scores(scores, descending=True)


def builtin_rankers(config: BaselineConfig | None = None) -> dict[str, Ranker]:
    cfg = config or BaselineConfig()
    rankers: dict[str, Ranker] = {
        "random_seeded": lambda train, period: rank_random(train, period, cfg.random_seed),
        "omission_gap": rank_omission,
        "recent_decay_hl20": lambda train, period: rank_recent_decay(train, period, 20.0),
    }
    for window in cfg.windows:
        rankers[f"hot_w{window}"] = lambda train, period, window=window: rank_hot(train, period, window)
        rankers[f"cold_w{window}"] = lambda train, period, window=window: rank_cold(train, period, window)
        rankers[f"hot_cold_blend_w{window}"] = (
            lambda train, period, window=window: rank_hot_cold_blend(
                train,
                period,
                window,
                cfg.hot_cold_blend_hot_weight,
            )
        )
    return rankers


def current_baseline_sources(
    train_draws: Sequence[Draw],
    target_period: str,
    config: BaselineConfig | None = None,
) -> tuple[NumberSource, ...]:
    """Build current NumberSource rows for each baseline ranker."""
    sources = []
    for name, ranker in builtin_rankers(config).items():
        sources.append(
            NumberSource.create(
                name=f"baseline_{name}",
                family="baseline",
                period=target_period,
                ranked_numbers=ranker(train_draws, target_period),
            )
        )
    return tuple(sources)


def historical_baseline_sources(
    draws: Sequence[Draw],
    min_train_periods: int = 24,
    config: BaselineConfig | None = None,
) -> tuple[NumberSource, ...]:
    """Walk-forward NumberSource rows for built-in baselines."""
    rankers = builtin_rankers(config)
    rows: list[NumberSource] = []
    ordered = sorted(draws, key=lambda draw: int(draw.period))
    for index in range(max(1, min_train_periods), len(ordered)):
        train = ordered[:index]
        target = ordered[index]
        for name, ranker in rankers.items():
            rows.append(
                NumberSource.create(
                    name=f"baseline_{name}",
                    family="baseline",
                    period=target.period,
                    ranked_numbers=ranker(train, target.period),
                    actual_numbers=target.numbers,
                )
            )
    return tuple(rows)


def random_expected_hits(top_k: int, draw_size: int = 20, population_size: int = 80) -> float:
    """E[overlap] for choosing top_k numbers before a fair draw."""
    return top_k * draw_size / float(population_size)


def hypergeom_pmf(k: int, picked: int, drawn: int = 20, population: int = 80) -> float:
    """P(overlap == k) under a fair without-replacement draw."""
    if k < 0 or k > picked or k > drawn:
        return 0.0
    return math.comb(drawn, k) * math.comb(population - drawn, picked - k) / math.comb(population, picked)


def hypergeom_tail(k: int, picked: int, drawn: int = 20, population: int = 80) -> float:
    return sum(hypergeom_pmf(hit, picked, drawn, population) for hit in range(k, min(picked, drawn) + 1))
