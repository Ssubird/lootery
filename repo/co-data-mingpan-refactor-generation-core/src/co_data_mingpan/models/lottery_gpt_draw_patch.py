"""Draw-level patch features for LotteryGPT prompt DRAW tokens."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.models.lottery_gpt_features import (
    ac_value,
    big_ratio,
    consecutive_ratio,
    multi_hot,
    odd_ratio,
    repeat_ratio,
    span,
    tail_entropy,
    zone_entropy,
)

ZONE_COUNT = 8
STRUCTURAL_DIM = 8
DRAW_PATCH_DIM = KENO8_MAX_NUMBER + STRUCTURAL_DIM + ZONE_COUNT
DRAW_TOKEN_ID = 2


def draw_patch_prompt_matrix(
    prompt_tokens: Sequence[int],
    context_draws: Sequence[Sequence[int]],
    *,
    block_size: int,
) -> np.ndarray:
    matrix = np.zeros((int(block_size), DRAW_PATCH_DIM), dtype=np.float32)
    draw_positions = [index for index, token in enumerate(prompt_tokens) if int(token) == DRAW_TOKEN_ID]
    patch_rows = draw_patch_rows(context_draws)
    for position, patch in zip(draw_positions, patch_rows):
        if position < int(block_size):
            matrix[position] = patch
    return matrix


def draw_patch_rows(context_draws: Sequence[Sequence[int]]) -> tuple[np.ndarray, ...]:
    rows = []
    previous = None
    for draw in context_draws:
        rows.append(draw_patch_vector(draw, previous))
        previous = draw
    rows.append(query_patch_vector(context_draws))
    return tuple(rows)


def draw_patch_vector(
    numbers: Sequence[int],
    previous_numbers: Sequence[int] | None = None,
) -> np.ndarray:
    structural = structural_values(numbers, previous_numbers)
    return np.concatenate([multi_hot(numbers), structural, zone_profile(numbers)]).astype(np.float32)


def query_patch_vector(context_draws: Sequence[Sequence[int]]) -> np.ndarray:
    if not context_draws:
        return np.zeros((DRAW_PATCH_DIM,), dtype=np.float32)
    recent = tuple(context_draws[-1])
    previous = tuple(context_draws[-2]) if len(context_draws) >= 2 else None
    frequency = np.mean([multi_hot(draw) for draw in context_draws], axis=0)
    return np.concatenate([frequency, structural_values(recent, previous), zone_profile(recent)]).astype(np.float32)


def structural_values(
    numbers: Sequence[int],
    previous_numbers: Sequence[int] | None = None,
) -> np.ndarray:
    repeat = repeat_ratio(previous_numbers or (), numbers) if previous_numbers else 0.0
    return np.asarray(
        [
            ac_value(numbers),
            span(numbers),
            repeat,
            odd_ratio(numbers),
            big_ratio(numbers),
            zone_entropy(numbers),
            tail_entropy(numbers),
            consecutive_ratio(numbers),
        ],
        dtype=np.float32,
    )


def zone_profile(numbers: Sequence[int]) -> np.ndarray:
    values = np.zeros((ZONE_COUNT,), dtype=np.float32)
    for number in numbers:
        index = (int(number) - KENO8_MIN_NUMBER) // 10
        if 0 <= index < ZONE_COUNT:
            values[index] += 1.0
    return values / max(1.0, float(len(tuple(numbers))))
