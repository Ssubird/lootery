"""Candidate construction contracts and the production implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from co_data_mingpan.evaluation.expanded_ticket_pool import (
    CandidatePoolConfig,
    CandidateTicket,
    build_period_candidate_pool,
)


@dataclass(frozen=True)
class CandidateBuildRequest:
    period: str
    residual_ranking: tuple[int, ...]
    source_gate_ranking: tuple[int, ...]
    past_hit4plus_tickets: tuple[tuple[int, ...], ...]
    pattern_tables: Any
    config: CandidatePoolConfig


@dataclass(frozen=True)
class CandidateBuildResult:
    candidates: tuple[CandidateTicket, ...]


class CandidateBuilder(Protocol):
    def build(self, request: CandidateBuildRequest) -> CandidateBuildResult: ...


class ExpandedPoolCandidateBuilder:
    def build(self, request: CandidateBuildRequest) -> CandidateBuildResult:
        candidates = build_period_candidate_pool(
            period=request.period,
            residual_aug_top20=request.residual_ranking,
            source_gate_top20=request.source_gate_ranking,
            past_hit4plus_tickets=request.past_hit4plus_tickets,
            pattern_tables=request.pattern_tables,
            config=request.config,
        )
        return CandidateBuildResult(candidates=tuple(candidates))
