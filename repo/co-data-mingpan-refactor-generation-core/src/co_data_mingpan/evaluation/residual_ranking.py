"""Pure-Python residual feedback for Keno8 rankings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER, KENO8_NUMBERS
from co_data_mingpan.number_utils import unique_numbers


@dataclass(frozen=True)
class ResidualAdapterConfig:
    top_k: int = 20
    decay: float = 0.98
    add_weight: float = 0.03
    suppress_weight: float = 0.0
    hit_weight: float = 0.05


@dataclass(frozen=True)
class ResidualFeedbackState:
    under_score: Mapping[int, float]
    over_score: Mapping[int, float]
    hit_score: Mapping[int, float]


def empty_residual_state() -> ResidualFeedbackState:
    zeros = {number: 0.0 for number in KENO8_NUMBERS}
    return ResidualFeedbackState(under_score=zeros, over_score=zeros, hit_score=zeros)


def residual_adapted_ranking(
    base_ranking: Sequence[int],
    state: ResidualFeedbackState,
    config: ResidualAdapterConfig,
) -> list[int]:
    base_scores = reciprocal_rank_scores(base_ranking)
    return sorted(
        KENO8_NUMBERS,
        key=lambda number: (-_adapted_score(number, base_scores, state, config), number),
    )


def update_residual_state(
    base_ranking: Sequence[int],
    actual_numbers: set[int] | frozenset[int],
    state: ResidualFeedbackState,
    config: ResidualAdapterConfig,
) -> ResidualFeedbackState:
    predicted = set(valid_full_ranking(base_ranking)[: config.top_k])
    actual = {int(number) for number in actual_numbers}
    return ResidualFeedbackState(
        under_score=_updated_scores(state.under_score, actual - predicted, config.decay),
        over_score=_updated_scores(state.over_score, predicted - actual, config.decay),
        hit_score=_updated_scores(state.hit_score, predicted & actual, config.decay),
    )


def valid_full_ranking(ranking: Sequence[int]) -> tuple[int, ...]:
    values = unique_numbers(ranking)
    for number in values:
        if number < KENO8_MIN_NUMBER or number > KENO8_MAX_NUMBER:
            raise ValueError(f"Keno8 number out of range: {number}")
    seen = set(values)
    return (*values, *(number for number in KENO8_NUMBERS if number not in seen))


def reciprocal_rank_scores(ranking: Sequence[int]) -> dict[int, float]:
    return {number: 1.0 / (index + 1) for index, number in enumerate(valid_full_ranking(ranking))}


def _adapted_score(
    number: int,
    base_scores: Mapping[int, float],
    state: ResidualFeedbackState,
    config: ResidualAdapterConfig,
) -> float:
    return (
        base_scores.get(number, 0.0)
        + config.add_weight * state.under_score.get(number, 0.0)
        - config.suppress_weight * state.over_score.get(number, 0.0)
        + config.hit_weight * state.hit_score.get(number, 0.0)
    )


def _updated_scores(current: Mapping[int, float], active: set[int], decay: float) -> dict[int, float]:
    if not 0.0 <= decay < 1.0:
        raise ValueError("residual decay must be in [0, 1)")
    return {
        number: decay * current.get(number, 0.0) + (1.0 - decay) * float(number in active)
        for number in KENO8_NUMBERS
    }
