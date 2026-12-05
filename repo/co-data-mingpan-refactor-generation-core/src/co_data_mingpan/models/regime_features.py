"""Short-horizon regime and source-aware reranking features for Keno8.

The goal is not to claim that a random draw has a deterministic regime.  The
module is an experimental adapter for measuring whether short-window deviations,
omission pressure, zone pressure, and mingpan/source ranks can improve a model's
ranking under strict walk-forward evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import math

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER

ALL_NUMBERS = tuple(range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1))


@dataclass(frozen=True)
class RegimeFeatureConfig:
    short_window: int = 12
    medium_window: int = 36
    long_window: int = 120
    half_life: float = 18.0
    source_cut: int = 20
    zone_size: int = 10


@dataclass(frozen=True)
class RegimeRerankWeights:
    base: float = 1.0
    source: float = 1.25
    short_momentum: float = 0.30
    mean_reversion: float = 0.20
    omission: float = 0.15
    zone_balance: float = 0.12
    last_draw_neighbor: float = 0.05


def multi_hot(numbers: Sequence[int]) -> np.ndarray:
    vector = np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    for number in numbers:
        value = int(number)
        if KENO8_MIN_NUMBER <= value <= KENO8_MAX_NUMBER:
            vector[value - 1] = 1.0
    return vector


def draw_matrix(draws: Sequence[Sequence[int]]) -> np.ndarray:
    if not draws:
        return np.zeros((0, KENO8_MAX_NUMBER), dtype=np.float64)
    return np.stack([multi_hot(draw) for draw in draws]).astype(np.float64)


def rank_score(ranking: Sequence[int], *, cut: int | None = None) -> np.ndarray:
    values = [int(number) for number in ranking if KENO8_MIN_NUMBER <= int(number) <= KENO8_MAX_NUMBER]
    if cut is not None:
        values = values[: max(0, int(cut))]
    score = np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    size = max(1, len(values))
    for index, number in enumerate(values, start=1):
        score[number - 1] = (size - index + 1) / size
    return score


def source_score(source_rankings: Sequence[Sequence[int]] | None, *, cut: int = 20) -> np.ndarray:
    if not source_rankings:
        return np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    rows = [rank_score(ranking, cut=cut) for ranking in source_rankings]
    if not rows:
        return np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    return normalize(np.mean(rows, axis=0))


def frequency_score(draws: Sequence[Sequence[int]], window: int) -> np.ndarray:
    recent = list(draws)[-max(1, int(window)) :]
    mat = draw_matrix(recent)
    if mat.size == 0:
        return np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    return normalize(mat.mean(axis=0))


def decayed_frequency(draws: Sequence[Sequence[int]], half_life: float = 18.0) -> np.ndarray:
    mat = draw_matrix(draws)
    if mat.size == 0:
        return np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    age = np.arange(mat.shape[0] - 1, -1, -1, dtype=np.float64)
    weights = np.exp(-math.log(2.0) * age / max(float(half_life), 1e-6))
    weighted = (mat * weights[:, None]).sum(axis=0) / weights.sum()
    return normalize(weighted)


def omission_score(draws: Sequence[Sequence[int]]) -> np.ndarray:
    gaps = np.full(KENO8_MAX_NUMBER, len(draws), dtype=np.float64)
    for age, draw in enumerate(reversed(draws), start=0):
        for number in draw:
            idx = int(number) - 1
            if 0 <= idx < KENO8_MAX_NUMBER and gaps[idx] == len(draws):
                gaps[idx] = age
    return normalize(gaps)


def zone_balance_score(draws: Sequence[Sequence[int]], zone_size: int = 10, window: int = 12) -> np.ndarray:
    recent = list(draws)[-max(1, int(window)) :]
    mat = draw_matrix(recent)
    zone_count = int(math.ceil(KENO8_MAX_NUMBER / max(1, int(zone_size))))
    if mat.size == 0:
        return np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    pressure = np.zeros(zone_count, dtype=np.float64)
    for zone in range(zone_count):
        start = zone * zone_size
        end = min(KENO8_MAX_NUMBER, start + zone_size)
        pressure[zone] = mat[:, start:end].mean()
    relief = 1.0 - normalize(pressure)
    score = np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    for number in ALL_NUMBERS:
        score[number - 1] = relief[(number - 1) // zone_size]
    return normalize(score)


def last_draw_neighbor_score(draws: Sequence[Sequence[int]]) -> np.ndarray:
    if not draws:
        return np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    score = np.zeros(KENO8_MAX_NUMBER, dtype=np.float64)
    for number in draws[-1]:
        for neighbor in (int(number) - 1, int(number) + 1):
            if KENO8_MIN_NUMBER <= neighbor <= KENO8_MAX_NUMBER:
                score[neighbor - 1] += 1.0
    return normalize(score)


def normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    low = float(np.min(arr)) if arr.size else 0.0
    high = float(np.max(arr)) if arr.size else 0.0
    if high <= low + 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - low) / (high - low)


def regime_components(
    history_draws: Sequence[Sequence[int]],
    *,
    source_rankings: Sequence[Sequence[int]] | None = None,
    config: RegimeFeatureConfig = RegimeFeatureConfig(),
) -> dict[str, np.ndarray]:
    short = frequency_score(history_draws, config.short_window)
    medium = frequency_score(history_draws, config.medium_window)
    long = frequency_score(history_draws, config.long_window)
    decayed = decayed_frequency(history_draws[-config.long_window :], config.half_life)
    omission = omission_score(history_draws[-config.long_window :])
    # Positive momentum means the number is recently more active than its long-window rate.
    momentum = normalize(0.55 * short + 0.45 * decayed - long)
    # Mean reversion favors cold/omitted numbers without completely ignoring the long base rate.
    reversion = normalize(0.65 * omission + 0.35 * (1.0 - short))
    return {
        "short_frequency": short,
        "medium_frequency": medium,
        "long_frequency": long,
        "decayed_frequency": decayed,
        "short_momentum": momentum,
        "mean_reversion": reversion,
        "omission": omission,
        "zone_balance": zone_balance_score(history_draws, config.zone_size, config.short_window),
        "last_draw_neighbor": last_draw_neighbor_score(history_draws),
        "source": source_score(source_rankings, cut=config.source_cut),
    }


def regime_score(
    history_draws: Sequence[Sequence[int]],
    *,
    source_rankings: Sequence[Sequence[int]] | None = None,
    config: RegimeFeatureConfig = RegimeFeatureConfig(),
    weights: RegimeRerankWeights = RegimeRerankWeights(),
) -> tuple[np.ndarray, dict[str, float]]:
    components = regime_components(history_draws, source_rankings=source_rankings, config=config)
    score = (
        weights.source * components["source"]
        + weights.short_momentum * components["short_momentum"]
        + weights.mean_reversion * components["mean_reversion"]
        + weights.omission * components["omission"]
        + weights.zone_balance * components["zone_balance"]
        + weights.last_draw_neighbor * components["last_draw_neighbor"]
    )
    diagnostics = {
        "source_signal_mean": round(float(components["source"].mean()), 6),
        "momentum_signal_mean": round(float(components["short_momentum"].mean()), 6),
        "reversion_signal_mean": round(float(components["mean_reversion"].mean()), 6),
        "omission_signal_mean": round(float(components["omission"].mean()), 6),
        "zone_balance_signal_mean": round(float(components["zone_balance"].mean()), 6),
    }
    return normalize(score), diagnostics


def regime_rerank(
    base_ranking: Sequence[int],
    history_draws: Sequence[Sequence[int]],
    *,
    source_rankings: Sequence[Sequence[int]] | None = None,
    config: RegimeFeatureConfig = RegimeFeatureConfig(),
    weights: RegimeRerankWeights = RegimeRerankWeights(),
) -> tuple[tuple[int, ...], dict[str, float]]:
    base = rank_score(base_ranking)
    adaptive, diagnostics = regime_score(history_draws, source_rankings=source_rankings, config=config, weights=weights)
    final = weights.base * normalize(base) + adaptive
    ranking = tuple(sorted(ALL_NUMBERS, key=lambda number: (-final[number - 1], number)))
    diagnostics.update(
        {
            "base_weight": weights.base,
            "source_weight": weights.source,
            "short_momentum_weight": weights.short_momentum,
            "mean_reversion_weight": weights.mean_reversion,
            "omission_weight": weights.omission,
            "zone_balance_weight": weights.zone_balance,
            "last_draw_neighbor_weight": weights.last_draw_neighbor,
        }
    )
    return ranking, diagnostics
