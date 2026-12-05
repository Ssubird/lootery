"""Backtest overfitting diagnostics for strategy return matrices."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Sequence

import numpy as np


def deflated_sharpe_ratio(
    *,
    sr_observed: float,
    n_trials: int,
    skewness: float,
    kurtosis: float,
    n_samples: int,
) -> float:
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")
    if n_samples <= 1:
        raise ValueError("n_samples must be greater than 1")
    sr = float(sr_observed)
    variance = 1.0 - float(skewness) * sr + ((float(kurtosis) - 1.0) / 4.0) * sr * sr
    if variance <= 0:
        raise ValueError("invalid Sharpe variance estimate")
    expected_max = _expected_max_sharpe(int(n_trials))
    standard_error = math.sqrt(variance / (int(n_samples) - 1.0))
    return round((sr - expected_max) / standard_error, 6)


def probability_of_backtest_overfitting(
    is_returns: Sequence[Sequence[float]],
    oos_returns: Sequence[Sequence[float]],
    *,
    n_partitions: int = 16,
) -> float:
    is_arr = _returns_matrix(is_returns, "is_returns")
    oos_arr = _returns_matrix(oos_returns, "oos_returns")
    if is_arr.shape != oos_arr.shape:
        raise ValueError(f"return matrices shape mismatch: {is_arr.shape} vs {oos_arr.shape}")
    if n_partitions <= 1:
        raise ValueError("n_partitions must be greater than 1")
    partitions = _partition_indices(is_arr.shape[0], int(n_partitions))
    overfit_count = 0
    evaluated = 0
    for test_idx in partitions:
        train_idx = np.setdiff1d(np.arange(is_arr.shape[0]), test_idx, assume_unique=True)
        if train_idx.size == 0 or test_idx.size == 0:
            continue
        winner = int(np.argmax(_sharpe_by_strategy(is_arr[train_idx])))
        oos_rank = _rank_descending(_sharpe_by_strategy(oos_arr[test_idx]))[winner]
        overfit_count += int(oos_rank > (oos_arr.shape[1] - 1) / 2.0)
        evaluated += 1
    if evaluated == 0:
        raise ValueError("no non-empty PBO partitions were evaluated")
    return round(float(overfit_count) / float(evaluated), 6)


def _expected_max_sharpe(n_trials: int) -> float:
    if n_trials == 1:
        return 0.0
    normal = NormalDist()
    euler_gamma = 0.5772156649015329
    first = normal.inv_cdf(1.0 - 1.0 / n_trials)
    second = normal.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float((1.0 - euler_gamma) * first + euler_gamma * second)


def _returns_matrix(values: Sequence[Sequence[float]], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _partition_indices(size: int, n_partitions: int) -> list[np.ndarray]:
    indices = np.arange(size)
    return [part for part in np.array_split(indices, min(size, n_partitions)) if part.size > 0]


def _sharpe_by_strategy(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    return np.divide(mean, std, out=np.zeros_like(mean), where=std > 0)


def _rank_descending(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-values, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(order), dtype=np.float64)
    return ranks
