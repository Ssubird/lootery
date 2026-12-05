"""Per-number lag and covariate features for LotteryGPT set scoring."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.lottery_gpt_features import frequency_vector, multi_hot, omission_vector, source_vector

NUMBER_COVARIATE_DIM = 7
SHORT_WINDOW = 12
MEDIUM_WINDOW = 36
LONG_WINDOW = 120
NEIGHBOR_RADIUS = 1


def number_covariate_matrix(
    rows: Sequence[Mapping[str, object]],
    target_index: int,
    *,
    source_rankings: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    history = [row_numbers(row) for row in settled_rows(rows[:target_index])]
    if not history:
        raise ValueError("number covariates require at least one settled history row")
    blocks = [
        frequency_vector(history, SHORT_WINDOW),
        frequency_vector(history, MEDIUM_WINDOW),
        frequency_vector(history, LONG_WINDOW),
        omission_vector(history[-LONG_WINDOW:]),
        multi_hot(history[-1]),
        neighbor_pressure(history[-1]),
        source_vector(source_rankings),
    ]
    return np.stack(blocks, axis=1).astype(np.float32)


def current_number_covariate_matrix(
    rows: Sequence[Mapping[str, object]],
    *,
    source_rankings: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    settled = settled_rows(rows)
    return number_covariate_matrix(settled, len(settled), source_rankings=source_rankings)


def neighbor_pressure(numbers: Sequence[int]) -> np.ndarray:
    scores = np.zeros((KENO8_MAX_NUMBER,), dtype=np.float64)
    for number in numbers:
        value = int(number)
        for neighbor in range(value - NEIGHBOR_RADIUS, value + NEIGHBOR_RADIUS + 1):
            if KENO8_MIN_NUMBER <= neighbor <= KENO8_MAX_NUMBER:
                scores[neighbor - KENO8_MIN_NUMBER] += NEIGHBOR_RADIUS + 1 - abs(neighbor - value)
    high = float(scores.max()) if scores.size else 0.0
    return scores / high if high > 0 else scores
