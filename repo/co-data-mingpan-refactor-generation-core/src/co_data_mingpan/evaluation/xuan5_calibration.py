"""Per-number calibration for xuan5 ticket policy."""

from __future__ import annotations

from typing import Mapping, Sequence

from co_data_mingpan.constants import KENO8_NUMBERS
from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.evaluation.xuan5_ticket_math import rank_bin, rank_position_map


def calibrated_probabilities(
    train_periods: Sequence[str],
    by: Mapping[tuple[str, str], RankingEvent],
    rankings: Mapping[str, Sequence[int]],
    *,
    config,
) -> dict[int, float]:
    if len(train_periods) < int(config.min_history):
        return {number: float(config.prior) for number in KENO8_NUMBERS}
    counts = calibration_counts(train_periods, by, config=config)
    bins = number_bins(rankings, config=config)
    return {number: smoothed_probability(bins[number], counts, config=config) for number in KENO8_NUMBERS}


def calibration_counts(
    periods: Sequence[str],
    by: Mapping[tuple[str, str], RankingEvent],
    *,
    config,
) -> dict[tuple[str, int], list[float]]:
    counts: dict[tuple[str, int], list[float]] = {}
    for period in periods:
        rankings = {name: by[(name, period)].ranked for name in required_models(config)}
        bins = number_bins(rankings, config=config)
        actual = by[(config.base_model, period)].actual
        for number, key in bins.items():
            row = counts.setdefault(key, [0.0, 0.0])
            row[0] += 1.0
            row[1] += 1.0 if number in actual else 0.0
    return counts


def number_bins(rankings: Mapping[str, Sequence[int]], *, config) -> dict[int, tuple[str, int]]:
    base_map = rank_position_map(rankings[config.base_model])
    consensus = consensus_counts(rankings, config)
    return {number: (rank_bin(base_map.get(number, 99)), min(consensus[number], 4)) for number in KENO8_NUMBERS}


def smoothed_probability(
    key: tuple[str, int],
    counts: Mapping[tuple[str, int], Sequence[float]],
    *,
    config,
) -> float:
    total, hits = counts.get(key, (0.0, 0.0))
    prior_mass = float(config.prior) * float(config.smoothing)
    return float((hits + prior_mass) / (total + float(config.smoothing)))


def required_models(config) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (config.base_model, config.front_model, config.residual_model, config.ret_model, config.mingpan_model)
        )
    )


def consensus_counts(rankings: Mapping[str, Sequence[int]], config) -> dict[int, int]:
    counts = {number: 0 for number in KENO8_NUMBERS}
    for name in required_models(config):
        for number in rankings[name][: int(config.top_pool_size)]:
            counts[int(number)] += 1
    return counts
