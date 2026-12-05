"""Structural feature vectors for feature-conditioned LotteryGPT."""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence
import math

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.models.dataset import row_numbers, settled_rows

ALL_NUMBERS = tuple(range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1))
NUMBER_COUNT = len(ALL_NUMBERS)
STRUCTURAL_SCALAR_DIM = 16
STRUCTURAL_VECTOR_BLOCKS = 6
STRUCTURAL_FEATURE_DIM = NUMBER_COUNT * STRUCTURAL_VECTOR_BLOCKS + STRUCTURAL_SCALAR_DIM
SHORT_WINDOW = 12
MEDIUM_WINDOW = 36
LONG_WINDOW = 120
ZONE_SIZE = 10
TAIL_COUNT = 10


def structural_feature_vector(
    rows: Sequence[Mapping[str, object]],
    target_index: int,
    *,
    source_rankings: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    history = [row_numbers(row) for row in settled_rows(rows[:target_index])]
    if not history:
        raise ValueError("structural features require at least one settled history row")
    blocks = [
        multi_hot(history[-1]),
        frequency_vector(history, SHORT_WINDOW),
        frequency_vector(history, MEDIUM_WINDOW),
        frequency_vector(history, LONG_WINDOW),
        omission_vector(history[-LONG_WINDOW:]),
        source_vector(source_rankings),
    ]
    return np.concatenate([*blocks, scalar_features(history, source_rankings)]).astype(np.float32)


def current_structural_feature_vector(
    rows: Sequence[Mapping[str, object]],
    *,
    source_rankings: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    settled = settled_rows(rows)
    return structural_feature_vector(settled, len(settled), source_rankings=source_rankings)


def multi_hot(numbers: Sequence[int]) -> np.ndarray:
    vector = np.zeros(NUMBER_COUNT, dtype=np.float64)
    for number in numbers:
        value = int(number)
        if KENO8_MIN_NUMBER <= value <= KENO8_MAX_NUMBER:
            vector[value - KENO8_MIN_NUMBER] = 1.0
    return vector


def frequency_vector(history: Sequence[Sequence[int]], window: int) -> np.ndarray:
    recent = list(history)[-max(1, int(window)) :]
    if not recent:
        return np.zeros(NUMBER_COUNT, dtype=np.float64)
    counts = np.zeros(NUMBER_COUNT, dtype=np.float64)
    for draw in recent:
        counts += multi_hot(draw)
    return counts / max(1.0, float(len(recent)))


def omission_vector(history: Sequence[Sequence[int]]) -> np.ndarray:
    gaps = np.full(NUMBER_COUNT, len(history), dtype=np.float64)
    for age, draw in enumerate(reversed(history)):
        for number in draw:
            index = int(number) - KENO8_MIN_NUMBER
            if 0 <= index < NUMBER_COUNT and gaps[index] == len(history):
                gaps[index] = age
    return normalize(gaps)


def source_vector(source_rankings: Sequence[Sequence[int]] | None) -> np.ndarray:
    if not source_rankings:
        return np.zeros(NUMBER_COUNT, dtype=np.float64)
    rows = [ranking_score(row) for row in source_rankings if row]
    if not rows:
        return np.zeros(NUMBER_COUNT, dtype=np.float64)
    return normalize(np.mean(rows, axis=0))


def ranking_score(ranking: Sequence[int]) -> np.ndarray:
    values = unique_numbers(ranking)
    size = max(1, len(values))
    scores = np.zeros(NUMBER_COUNT, dtype=np.float64)
    for rank, number in enumerate(values, start=1):
        scores[number - KENO8_MIN_NUMBER] = (size - rank + 1) / size
    return scores


def scalar_features(
    history: Sequence[Sequence[int]],
    source_rankings: Sequence[Sequence[int]] | None,
) -> np.ndarray:
    last = tuple(history[-1])
    recent = tuple(history[-7:])
    values = [
        min(1.0, len(history) / 2500.0),
        span(last),
        ac_value(last),
        odd_ratio(last),
        big_ratio(last),
        zone_entropy(last),
        tail_entropy(last),
        consecutive_ratio(last),
        repeat_ratio(history[-2], history[-1]) if len(history) >= 2 else 0.0,
        mean_metric(recent, span),
        mean_metric(recent, ac_value),
        mean_metric(recent, odd_ratio),
        mean_metric(recent, zone_entropy),
        recent_repeat_mean(recent),
        min(1.0, len(source_rankings or ()) / 8.0),
        source_overlap_mean(source_rankings),
    ]
    return np.asarray(values, dtype=np.float64)


def span(numbers: Sequence[int]) -> float:
    values = unique_numbers(numbers)
    if not values:
        return 0.0
    return (max(values) - min(values)) / max(1.0, float(KENO8_MAX_NUMBER - KENO8_MIN_NUMBER))


def ac_value(numbers: Sequence[int]) -> float:
    values = unique_numbers(numbers)
    diffs = {right - left for index, left in enumerate(values) for right in values[index + 1 :]}
    raw = max(0, len(diffs) - max(0, len(values) - 1))
    return raw / max(1.0, float(KENO8_MAX_NUMBER - KENO8_MIN_NUMBER))


def odd_ratio(numbers: Sequence[int]) -> float:
    values = unique_numbers(numbers)
    return sum(number % 2 for number in values) / max(1.0, float(len(values)))


def big_ratio(numbers: Sequence[int]) -> float:
    values = unique_numbers(numbers)
    midpoint = (KENO8_MIN_NUMBER + KENO8_MAX_NUMBER) / 2.0
    return sum(number > midpoint for number in values) / max(1.0, float(len(values)))


def zone_entropy(numbers: Sequence[int]) -> float:
    return normalized_entropy(((number - 1) // ZONE_SIZE for number in unique_numbers(numbers)), int(math.ceil(NUMBER_COUNT / ZONE_SIZE)))


def tail_entropy(numbers: Sequence[int]) -> float:
    return normalized_entropy((number % TAIL_COUNT for number in unique_numbers(numbers)), TAIL_COUNT)


def consecutive_ratio(numbers: Sequence[int]) -> float:
    values = unique_numbers(numbers)
    gaps = sum(1 for left, right in zip(values, values[1:]) if right - left == 1)
    return gaps / max(1.0, float(len(values) - 1))


def repeat_ratio(left: Sequence[int], right: Sequence[int]) -> float:
    return len(set(left) & set(right)) / max(1.0, float(len(unique_numbers(right))))


def recent_repeat_mean(draws: Sequence[Sequence[int]]) -> float:
    if len(draws) < 2:
        return 0.0
    values = [repeat_ratio(left, right) for left, right in zip(draws, draws[1:])]
    return float(np.mean(values)) if values else 0.0


def mean_metric(draws: Sequence[Sequence[int]], metric) -> float:
    values = [float(metric(draw)) for draw in draws if draw]
    return float(np.mean(values)) if values else 0.0


def source_overlap_mean(source_rankings: Sequence[Sequence[int]] | None) -> float:
    rows = [set(unique_numbers(row)[:12]) for row in source_rankings or () if row]
    if len(rows) < 2:
        return 0.0
    values = [len(left & right) / 12.0 for index, left in enumerate(rows) for right in rows[index + 1 :]]
    return float(np.mean(values)) if values else 0.0


def normalized_entropy(values: Sequence[int], bucket_count: int) -> float:
    counts = Counter(int(value) for value in values)
    total = sum(counts.values())
    if total <= 0 or bucket_count <= 1:
        return 0.0
    entropy = -sum((count / total) * math.log(count / total) for count in counts.values())
    return float(entropy / math.log(bucket_count))


def unique_numbers(numbers: Sequence[int]) -> tuple[int, ...]:
    result = sorted({int(number) for number in numbers if KENO8_MIN_NUMBER <= int(number) <= KENO8_MAX_NUMBER})
    return tuple(result)


def normalize(values: np.ndarray) -> np.ndarray:
    low = float(values.min()) if values.size else 0.0
    high = float(values.max()) if values.size else 0.0
    if high <= low + 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values - low) / (high - low)
