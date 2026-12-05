"""Historical similarity retrieval for LotteryGPT prompt memory tokens."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.lottery_gpt_features import current_structural_feature_vector, structural_feature_vector

MIN_RETRIEVAL_HISTORY = 1


def retrieval_rankings_by_period(
    rows: Sequence[Mapping[str, object]],
    *,
    context_draws: int,
    retrieval_count: int,
    retrieval_top_k: int,
) -> dict[str, tuple[tuple[int, ...], ...]]:
    count = int(retrieval_count)
    if count <= 0:
        return {}
    settled = settled_rows(rows)
    indices = tuple(range(max(MIN_RETRIEVAL_HISTORY, int(context_draws)), len(settled)))
    features = _feature_matrix(settled, indices)
    return {
        str(settled[index].get("period")): _retrieved_draws(
            settled,
            indices,
            features,
            row_position,
            retrieval_count=count,
            retrieval_top_k=retrieval_top_k,
        )
        for row_position, index in enumerate(indices)
    }


def current_retrieval_rankings(
    rows: Sequence[Mapping[str, object]],
    *,
    context_draws: int,
    retrieval_count: int,
    retrieval_top_k: int,
) -> tuple[tuple[int, ...], ...]:
    count = int(retrieval_count)
    if count <= 0:
        return ()
    settled = settled_rows(rows)
    indices = tuple(range(max(MIN_RETRIEVAL_HISTORY, int(context_draws)), len(settled)))
    if not indices:
        return ()
    features = _feature_matrix(settled, indices)
    current = _normalize_rows(np.asarray([current_structural_feature_vector(settled)], dtype=np.float32))[0]
    scores = features @ current
    selected = _top_positions(scores, count)
    return tuple(_top_numbers(row_numbers(settled[indices[position]]), retrieval_top_k) for position in selected)


def _feature_matrix(
    settled: Sequence[Mapping[str, object]],
    indices: Sequence[int],
) -> np.ndarray:
    values = [structural_feature_vector(settled, index) for index in indices]
    return _normalize_rows(np.asarray(values, dtype=np.float32))


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.clip(norms, 1e-9, None)


def _retrieved_draws(
    settled: Sequence[Mapping[str, object]],
    indices: Sequence[int],
    features: np.ndarray,
    row_position: int,
    *,
    retrieval_count: int,
    retrieval_top_k: int,
) -> tuple[tuple[int, ...], ...]:
    if row_position <= 0:
        return ()
    scores = features[:row_position] @ features[row_position]
    selected = _top_positions(scores, retrieval_count)
    return tuple(_top_numbers(row_numbers(settled[indices[position]]), retrieval_top_k) for position in selected)


def _top_positions(scores: np.ndarray, limit: int) -> tuple[int, ...]:
    if scores.size <= 0:
        return ()
    order = np.argsort(-scores, kind="mergesort")
    return tuple(int(position) for position in order[: max(0, int(limit))])


def _top_numbers(numbers: Sequence[int], top_k: int) -> tuple[int, ...]:
    return tuple(int(number) for number in numbers[: max(0, int(top_k))])
