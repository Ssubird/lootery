"""Small, explainable mixture-of-experts fusion for Keno8 rankings."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.data.repositories import Draw
from co_data_mingpan.fusion.metrics import hit_count
from co_data_mingpan.models.experts import ExpertScores, normalize, ranking_from_scores
from co_data_mingpan.sources.models import NumberSource


@dataclass(frozen=True)
class MoERouterConfig:
    top_k: int = 12
    temperature: float = 0.35
    min_weight: float = 0.02
    default_weight: float = 1.0


@dataclass(frozen=True)
class MoEFusionResult:
    ranking: tuple[int, ...]
    probabilities: tuple[float, ...]
    weights: Mapping[str, float]
    expert_count: int


def softmax(values: Sequence[float], temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    temp = max(float(temperature), 1e-6)
    arr = arr / temp
    arr = arr - float(arr.max())
    exp = np.exp(arr)
    total = float(exp.sum())
    return exp / total if total > 0 else np.ones_like(exp) / len(exp)


def static_router_weights(
    experts: Sequence[ExpertScores],
    config: MoERouterConfig | None = None,
) -> dict[str, float]:
    cfg = config or MoERouterConfig()
    if not experts:
        raise ValueError("at least one expert is required")
    raw = np.asarray([cfg.default_weight for _ in experts], dtype=np.float64)
    weights = softmax(raw, temperature=1.0)
    # Keep every expert alive with a tiny floor for diagnostic visibility.
    weights = weights * (1.0 - cfg.min_weight * len(experts)) + cfg.min_weight
    weights = weights / weights.sum()
    return {expert.name: float(weight) for expert, weight in zip(experts, weights)}


def recent_performance_router_weights(
    historical_expert_rankings: Mapping[str, Mapping[str, Sequence[int]]],
    actual_by_period: Mapping[str, frozenset[int]],
    config: MoERouterConfig | None = None,
) -> dict[str, float]:
    """Route by recent top-k hit performance for historical expert rankings.

    expected input: expert -> period -> ranked numbers.  Only periods with actuals
    are used.  If no usable history exists, caller should fall back to static.
    """
    cfg = config or MoERouterConfig()
    names = sorted(historical_expert_rankings)
    means: list[float] = []
    for name in names:
        hits = []
        for period, ranked in historical_expert_rankings[name].items():
            actual = actual_by_period.get(str(period))
            if actual:
                hits.append(hit_count(tuple(ranked)[: cfg.top_k], actual))
        means.append(float(np.mean(hits)) if hits else 0.0)
    weights = softmax(means, temperature=cfg.temperature)
    if names and cfg.min_weight > 0:
        weights = weights * (1.0 - cfg.min_weight * len(names)) + cfg.min_weight
        weights = weights / weights.sum()
    return {name: float(weight) for name, weight in zip(names, weights)}


def fuse_experts(
    experts: Sequence[ExpertScores],
    weights: Mapping[str, float] | None = None,
    config: MoERouterConfig | None = None,
) -> MoEFusionResult:
    cfg = config or MoERouterConfig()
    if not experts:
        raise ValueError("at least one expert is required")
    resolved_weights = dict(weights or static_router_weights(experts, cfg))
    missing = [expert.name for expert in experts if expert.name not in resolved_weights]
    if missing:
        raise ValueError(f"missing weights for experts: {missing}")
    total_weight = sum(max(0.0, float(resolved_weights[expert.name])) for expert in experts)
    if total_weight <= 0:
        raise ValueError("expert weights must sum to a positive value")
    combined = np.zeros_like(experts[0].scores, dtype=np.float64)
    normalized_weights: dict[str, float] = {}
    for expert in experts:
        weight = max(0.0, float(resolved_weights[expert.name])) / total_weight
        normalized_weights[expert.name] = weight
        combined += weight * normalize(expert.scores)
    probs = probability_like(combined)
    return MoEFusionResult(
        ranking=ranking_from_scores(probs),
        probabilities=tuple(float(value) for value in probs),
        weights=normalized_weights,
        expert_count=len(experts),
    )


def probability_like(scores: Sequence[float], expected_draw_size: float = 20.0) -> np.ndarray:
    """Convert arbitrary scores to a probability-like 80-vector.

    Keno8 sample data uses 20 drawn numbers out of 80, so the unconditional
    marginal probability is about 0.25.  We scale a sigmoid transform to keep the
    average in that neighborhood for sampler stability.
    """
    arr = normalize(scores)
    centered = arr - float(arr.mean())
    logits = centered / (float(arr.std()) + 1e-6)
    sigmoid = 1.0 / (1.0 + np.exp(-logits))
    target_mean = expected_draw_size / len(sigmoid)
    scaled = sigmoid * (target_mean / max(float(sigmoid.mean()), 1e-6))
    return np.clip(scaled, 1e-4, 0.999)


def build_moe_source(
    period: str,
    experts: Sequence[ExpertScores],
    weights: Mapping[str, float] | None = None,
    config: MoERouterConfig | None = None,
) -> NumberSource:
    result = fuse_experts(experts, weights, config)
    return NumberSource.create(
        name="lottery_moe_line",
        family="lottery_moe",
        period=period,
        ranked_numbers=result.ranking,
        metadata={
            "expert_count": result.expert_count,
            "weights": dict(result.weights),
            "top20_probabilities": [round(result.probabilities[number - 1], 6) for number in result.ranking[:20]],
        },
    )
