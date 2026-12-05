"""Stable domain interfaces for prediction generation."""

from co_data_mingpan.domain.candidates import (
    CandidateBuildRequest,
    CandidateBuildResult,
    CandidateBuilder,
    ExpandedPoolCandidateBuilder,
)
from co_data_mingpan.domain.features import (
    FeatureBuildRequest,
    FeatureBuildResult,
    FeatureBuilder,
    PairwiseFeatureBuilder,
)
from co_data_mingpan.domain.selection import (
    DiversityPortfolioSelector,
    PortfolioSelectionRequest,
    PortfolioSelectionResult,
    PortfolioSelector,
    RankedCandidate,
    SelectedTicket,
)

__all__ = [
    "CandidateBuildRequest",
    "CandidateBuildResult",
    "CandidateBuilder",
    "DiversityPortfolioSelector",
    "ExpandedPoolCandidateBuilder",
    "FeatureBuildRequest",
    "FeatureBuildResult",
    "FeatureBuilder",
    "PortfolioSelectionRequest",
    "PortfolioSelectionResult",
    "PortfolioSelector",
    "RankedCandidate",
    "SelectedTicket",
    "PairwiseFeatureBuilder",
]
