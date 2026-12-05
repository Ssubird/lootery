"""Public generation adapter shared by verifier-based pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.domain.candidates import ExpandedPoolCandidateBuilder
from co_data_mingpan.domain.features import PairwiseFeatureBuilder
from co_data_mingpan.domain.forward import (
    ForwardBuildRequest,
    ForwardBuildResult,
    ForwardServices,
    build_forward_inputs,
)
from co_data_mingpan.domain.selection import (
    DiversityPortfolioSelector,
    PortfolioSelector,
    ScoredPortfolioRequest,
    build_portfolio,
)
from co_data_mingpan.evaluation.ranking_cache import read_ranking_candidate_cache
from co_data_mingpan.predict import pairwise_ticket_verifier as verifier

UPSTREAM_CANDIDATE = "gpt_data"


@dataclass(frozen=True)
class VerifierGenerationServices:
    forward: ForwardServices
    portfolio_selector: PortfolioSelector

    @classmethod
    def production(cls) -> "VerifierGenerationServices":
        return cls(
            forward=ForwardServices(
                candidate_builder=ExpandedPoolCandidateBuilder(),
                feature_builder=PairwiseFeatureBuilder(
                    verifier.build_feature_context,
                    verifier.feature_dict_from_context,
                ),
            ),
            portfolio_selector=DiversityPortfolioSelector(),
        )


@dataclass(frozen=True)
class VerifierForwardRequest:
    target_period: str
    upstream_rankings: Mapping[str, Sequence[int]]
    current_upstream_ranking: Sequence[int]
    residual_memory: Mapping[str, Any]
    train_rows: Sequence[Mapping[str, Any]]
    actual_by_period: Mapping[str, set[int]]
    config: verifier.PairwiseVerifierConfig


def build(
    request: VerifierForwardRequest,
    services: VerifierGenerationServices,
) -> ForwardBuildResult:
    return build_forward_inputs(
        ForwardBuildRequest(
            target_period=request.target_period,
            upstream_rankings=request.upstream_rankings,
            current_upstream_ranking=request.current_upstream_ranking,
            residual_memory=request.residual_memory,
            train_rows=request.train_rows,
            actual_by_period=request.actual_by_period,
            candidate_config=request.config.candidate_pool_config,
            feature_index=tuple(verifier.FEATURE_INDEX),
        ),
        services.forward,
    )


def load_current_upstream_ranking(
    base_events_path: Path,
    candidate: str = UPSTREAM_CANDIDATE,
) -> tuple[int, ...]:
    """Load the open-period ranking produced beside a base-events artifact."""
    cache_path = base_events_path.parent / "ranking_candidate_cache.json"
    cache = read_ranking_candidate_cache(cache_path)
    ranking = cache.current_by_name.get(candidate)
    if not ranking:
        raise KeyError(
            f"{cache_path} has no current ranking for {candidate!r}; "
            f"available: {sorted(cache.current_by_name)}"
        )
    return tuple(ranking)


def select_portfolio(
    request: ScoredPortfolioRequest,
    services: VerifierGenerationServices,
) -> Mapping[str, object]:
    return build_portfolio(request, services.portfolio_selector)
