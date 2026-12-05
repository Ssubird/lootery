"""Offline GRPO-style optimizer over source mixture weights.

The reward is computed from historical settled draws.  This is deliberately a
policy optimizer for rank/probability sources, not a direct lottery predictor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class OfflineGRPOConfig:
    iterations: int = 80
    group_size: int = 32
    learning_rate: float = 0.55
    concentration: float = 80.0
    entropy_bonus: float = 0.01
    seed: int = 20260513


@dataclass(frozen=True)
class OfflineGRPOResult:
    weights: Mapping[str, float]
    reward: float
    trace: tuple[dict[str, float], ...]


def softmax(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr - float(arr.max())
    exp = np.exp(arr)
    return exp / max(float(exp.sum()), 1e-12)


def blend_probabilities(source_probabilities: np.ndarray, weights: Sequence[float]) -> np.ndarray:
    probs = np.asarray(source_probabilities, dtype=np.float64)
    weight_arr = np.asarray(weights, dtype=np.float64)
    if probs.ndim != 3:
        raise ValueError(f"source_probabilities must be sources x periods x 80, got {probs.shape}")
    if weight_arr.shape != (probs.shape[0],):
        raise ValueError(f"weights shape mismatch: {weight_arr.shape} vs sources={probs.shape[0]}")
    weight_arr = np.clip(weight_arr, 0.0, None)
    weight_arr = weight_arr / max(float(weight_arr.sum()), 1e-12)
    return np.einsum("s,spe->pe", weight_arr, probs)


def ranking_hits(probabilities: np.ndarray, labels: np.ndarray, cut: int) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if probs.shape != y.shape:
        raise ValueError(f"probabilities/labels shape mismatch: {probs.shape} vs {y.shape}")
    top = np.argpartition(-probs, kth=cut - 1, axis=1)[:, :cut]
    return np.asarray([int(y[index, row].sum()) for index, row in enumerate(top)], dtype=np.int64)


def reward_from_probabilities(probabilities: np.ndarray, labels: np.ndarray) -> float:
    top12 = ranking_hits(probabilities, labels, 12)
    top20 = ranking_hits(probabilities, labels, 20)
    top8 = ranking_hits(probabilities, labels, 8)
    zero_penalty = np.mean(top12 == 0)
    return float(np.mean(top12) + 0.22 * np.mean(top20) + 0.12 * np.mean(top8) - 0.35 * zero_penalty)


def summarize_probabilities(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for cut in (5, 8, 12, 20):
        hits = ranking_hits(probabilities, labels, cut).tolist()
        result[f"top{cut}"] = {
            "avg": round(float(np.mean(hits)), 4) if hits else 0.0,
            "ge3": sum(value >= 3 for value in hits),
            "ge4": sum(value >= 4 for value in hits),
            "ge5": sum(value >= 5 for value in hits),
            "zero": sum(value == 0 for value in hits),
            "min": min(hits) if hits else 0,
            "max": max(hits) if hits else 0,
            "exact": {str(value): hits.count(value) for value in sorted(set(hits))},
        }
    return result


def optimize_source_weights(
    source_names: Sequence[str],
    source_probabilities: np.ndarray,
    labels: np.ndarray,
    config: OfflineGRPOConfig | None = None,
) -> OfflineGRPOResult:
    cfg = config or OfflineGRPOConfig()
    names = tuple(str(name) for name in source_names)
    probs = np.asarray(source_probabilities, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if probs.shape[0] != len(names):
        raise ValueError("source_names length must match first probability axis")
    rng = np.random.default_rng(cfg.seed)
    logits = np.zeros(len(names), dtype=np.float64)
    trace: list[dict[str, float]] = []

    for _iteration in range(cfg.iterations):
        base = softmax(logits)
        alpha = np.clip(base * cfg.concentration, 1e-3, None)
        group = rng.dirichlet(alpha, size=cfg.group_size)
        rewards = np.asarray([reward_from_probabilities(blend_probabilities(probs, row), y) for row in group], dtype=np.float64)
        advantages = (rewards - float(rewards.mean())) / (float(rewards.std()) + 1e-9)
        grad = np.mean((group - base) * advantages[:, None], axis=0)
        entropy_grad = -np.log(np.clip(base, 1e-9, 1.0))
        entropy_grad = entropy_grad - float(entropy_grad.mean())
        logits += cfg.learning_rate * (grad + cfg.entropy_bonus * entropy_grad)
        best = int(np.argmax(rewards))
        trace.append(
            {
                "avg_reward": round(float(rewards.mean()), 6),
                "best_reward": round(float(rewards[best]), 6),
                "worst_reward": round(float(rewards.min()), 6),
            }
        )

    weights = softmax(logits)
    reward = reward_from_probabilities(blend_probabilities(probs, weights), y)
    return OfflineGRPOResult(
        weights={name: float(weight) for name, weight in zip(names, weights)},
        reward=round(float(reward), 6),
        trace=tuple(trace),
    )
