"""Feature construction contracts for candidate scoring."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence

from co_data_mingpan.evaluation.expanded_ticket_pool import CandidateTicket

FeatureVector = tuple[float, ...]
FeatureContextFactory = Callable[..., Any]
ContextFeatureFunction = Callable[[CandidateTicket, Any], Mapping[str, float]]


@dataclass(frozen=True)
class FeatureBuildRequest:
    period: str
    candidates: tuple[CandidateTicket, ...]
    events: Mapping[str, Sequence[int]]
    residual_memory: Mapping[str, Any]
    policy_rows: Mapping[str, Mapping[str, Mapping[str, Any]]]
    pattern_tables: Any
    feature_index: tuple[str, ...]


@dataclass(frozen=True)
class FeatureBuildResult:
    features: Mapping[tuple[int, ...], FeatureVector]


class FeatureBuilder(Protocol):
    def build(self, request: FeatureBuildRequest) -> FeatureBuildResult: ...


class PairwiseFeatureBuilder:
    def __init__(
        self,
        context_factory: FeatureContextFactory,
        feature_function: ContextFeatureFunction,
    ) -> None:
        self._context_factory = context_factory
        self._feature_function = feature_function

    def build(self, request: FeatureBuildRequest) -> FeatureBuildResult:
        context = self._context_factory(
            request.period,
            request.events,
            request.residual_memory,
            request.policy_rows,
            request.pattern_tables,
        )
        features = {
            item.ticket: self._vector(item, context, request.feature_index)
            for item in request.candidates
        }
        return FeatureBuildResult(features=MappingProxyType(features))

    def _vector(
        self,
        item: CandidateTicket,
        context: Any,
        feature_index: Sequence[str],
    ) -> FeatureVector:
        values = self._feature_function(item, context)
        return tuple(float(values[key]) for key in feature_index)
