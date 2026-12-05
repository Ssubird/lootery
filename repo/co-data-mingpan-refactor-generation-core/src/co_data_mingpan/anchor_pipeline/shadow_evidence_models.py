"""Immutable contracts shared by shadow ticket generation and reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from co_data_mingpan.evaluation.lockbox_gateway import ResearchHistory
from co_data_mingpan.evaluation.ticket_policy_evidence import TicketEvidence


@dataclass(frozen=True)
class AnchorSet:
    period: str
    anchors: tuple[int, ...]
    source: str


@dataclass(frozen=True)
class CandidateView:
    number: int
    position: int
    selected: bool
    data: bool
    residual: bool
    support: int


@dataclass(frozen=True)
class AnchorConfirmation:
    anchor: int
    band: tuple[int, ...]
    level: str
    fusion_zone: bool
    residual_zone: bool
    fusion_exact: bool
    residual_exact: bool
    hedge_number: int
    hedge_score: float


@dataclass(frozen=True)
class GateContext:
    ticket_mode: str
    evidence_status: str
    target_period: str
    evidence_period: str
    period_matches: bool
    failed_checks: tuple[str, ...]


@dataclass(frozen=True)
class PayloadInputs:
    focused_anchor: Mapping[str, Any]
    rows: Sequence[Mapping[str, Any]]
    current: Mapping[str, Any]
    started: float
    rank_audit: Mapping[str, Any]
    gate: GateContext
    evidence: TicketEvidence
    research_history: ResearchHistory
