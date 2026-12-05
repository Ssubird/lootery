"""One-candidate observation registry for fixed-lambda source weighting."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from co_data_mingpan.evaluation.run_guard import assert_not_falsified
from co_data_mingpan.update_registry import ForwardRegistry

FIXED_LAMBDA = 0.97
FORWARD_PERIODS = 120
OBSERVATION_ONLY = "observation_only"
SHADOW_MODE = "shadow"


@dataclass(frozen=True)
class SourceObservation:
    period: str
    source_metrics: Mapping[str, float]
    baseline_metric: float


@dataclass(frozen=True)
class FixedLambdaCandidate:
    candidate_id: str = "fixed_lambda_0_97"
    decay_lambda: float = FIXED_LAMBDA
    required_forward_periods: int = FORWARD_PERIODS
    decision: str = OBSERVATION_ONLY
    evidence_status: str = SHADOW_MODE
    execution_mode: str = SHADOW_MODE
    production_promotion_allowed: bool = False


class FixedLambdaForwardAudit:
    def __init__(self, registry_path: Path, *, execution_mode: str = SHADOW_MODE) -> None:
        assert_not_falsified(
            "dynamic_source_weighting",
            context="fixed_lambda_source_weighting_shadow",
            mode="warn",
        )
        if execution_mode != SHADOW_MODE:
            raise ValueError("dynamic source weighting is shadow-only and cannot run in production")
        self._registry = ForwardRegistry(registry_path)
        self._candidate = FixedLambdaCandidate()

    @property
    def candidate(self) -> FixedLambdaCandidate:
        return self._candidate

    def append(self, observation: SourceObservation) -> Mapping[str, object]:
        if not observation.source_metrics:
            raise ValueError("source_metrics must not be empty")
        payload = {
            "period": str(observation.period),
            "candidate": asdict(self._candidate),
            "source_metrics": {
                str(name): float(value)
                for name, value in sorted(observation.source_metrics.items())
            },
            "baseline_metric": float(observation.baseline_metric),
            "weighted_metric": exponentially_weighted_metric(
                tuple(observation.source_metrics.values()),
                decay_lambda=self._candidate.decay_lambda,
            ),
            "sampling_unit": "period",
        }
        return self._registry.append(payload)

    def status(self, periods: Sequence[str]) -> Mapping[str, object]:
        unique_periods = tuple(dict.fromkeys(map(str, periods)))
        completed = len(unique_periods)
        return {
            "candidate": asdict(self._candidate),
            "forward_periods_completed": completed,
            "ready_for_review": completed >= self._candidate.required_forward_periods,
            "decision": OBSERVATION_ONLY,
            "production_promotion_allowed": False,
        }


def exponentially_weighted_metric(
    values: Sequence[float],
    *,
    decay_lambda: float = FIXED_LAMBDA,
) -> float:
    if decay_lambda != FIXED_LAMBDA:
        raise ValueError(f"only the preregistered lambda={FIXED_LAMBDA} is allowed")
    if not values:
        raise ValueError("values must not be empty")
    weights = tuple(decay_lambda**offset for offset in reversed(range(len(values))))
    denominator = math.fsum(weights)
    return math.fsum(value * weight for value, weight in zip(values, weights, strict=True)) / denominator
