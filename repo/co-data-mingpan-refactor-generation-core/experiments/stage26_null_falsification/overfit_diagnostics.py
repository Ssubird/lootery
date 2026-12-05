"""Overfit diagnostics for Stage26 strategy return matrices."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.evaluation.deflated_sharpe import deflated_sharpe_ratio, probability_of_backtest_overfitting


def strategy_overfit_report(returns_by_strategy: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    names = tuple(sorted(returns_by_strategy))
    if len(names) < 2:
        raise ValueError("at least two strategies are required for overfit diagnostics")
    matrix = _return_matrix(returns_by_strategy, names)
    split = matrix.shape[0] // 2
    if split == 0 or split == matrix.shape[0]:
        raise ValueError("return matrix needs at least two periods")
    rows = [
        _strategy_row(name, matrix[:, index], n_trials=len(names))
        for index, name in enumerate(names)
    ]
    return {
        "strategy_count": len(names),
        "period_count": int(matrix.shape[0]),
        "pbo": probability_of_backtest_overfitting(matrix[:split], matrix[split:], n_partitions=16),
        "top_by_dsr": sorted(rows, key=lambda row: row["deflated_sharpe"], reverse=True)[:20],
    }


def _return_matrix(returns_by_strategy: Mapping[str, Sequence[float]], names: Sequence[str]) -> np.ndarray:
    lengths = {len(returns_by_strategy[name]) for name in names}
    if len(lengths) != 1:
        raise ValueError(f"all strategies must have equal return lengths: {sorted(lengths)}")
    matrix = np.asarray([returns_by_strategy[name] for name in names], dtype=np.float64).T
    if not np.isfinite(matrix).all():
        raise ValueError("return matrix contains non-finite values")
    return matrix


def _strategy_row(name: str, values: np.ndarray, *, n_trials: int) -> dict[str, Any]:
    sr = _sharpe(values)
    skewness = _skewness(values)
    kurtosis = _kurtosis(values)
    return {
        "name": name,
        "sharpe": round(sr, 6),
        "skewness": round(skewness, 6),
        "kurtosis": round(kurtosis, 6),
        "deflated_sharpe": deflated_sharpe_ratio(
            sr_observed=sr,
            n_trials=n_trials,
            skewness=skewness,
            kurtosis=kurtosis,
            n_samples=len(values),
        ),
    }


def _sharpe(values: np.ndarray) -> float:
    std = float(values.std())
    if std == 0.0:
        return 0.0
    return float(values.mean() / std)


def _skewness(values: np.ndarray) -> float:
    centered = values - values.mean()
    std = float(values.std())
    if std == 0.0:
        return 0.0
    return float(np.mean((centered / std) ** 3))


def _kurtosis(values: np.ndarray) -> float:
    centered = values - values.mean()
    std = float(values.std())
    if std == 0.0:
        return 3.0
    return max(1.01, float(np.mean((centered / std) ** 4)))
