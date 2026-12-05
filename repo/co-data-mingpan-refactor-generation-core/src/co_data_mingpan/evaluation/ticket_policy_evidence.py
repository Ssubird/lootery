"""Matched-null and forward-only evidence assembly for the six-number policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from co_data_mingpan.constants import KENO8_DRAW_SIZE
from co_data_mingpan.evaluation.constrained_null import (
    ConstraintSpec,
    MatchedNullResult,
    matched_ticket_metrics,
)
from co_data_mingpan.evaluation.evidence_gate import (
    FORWARD_MIN_PERIODS,
    EvidenceDecision,
    EvidenceRecord,
    evaluate_with_details,
)
from co_data_mingpan.evaluation.policy_forward_registry import PolicyEpoch

POLICY_ID = "ticket_policy_seed6_v1"
NULL_ID = "matched_fixed_ticket_hypergeom_v1"
CANDIDATE_COUNT = 1
TICKET_SPEC = ConstraintSpec(universe_size=80, count=6, min_distance=1)


@dataclass(frozen=True)
class TicketEvidence:
    record: EvidenceRecord
    decision: EvidenceDecision

    def payload(self) -> dict[str, Any]:
        metrics = asdict(self.record.metrics)
        return {
            "policy_id": self.record.policy_id,
            "status": self.decision.status,
            "null_id": self.record.null_id,
            "candidate_count": self.record.candidate_count,
            "rules_frozen_at": self.record.rules_frozen_at,
            "rules_fingerprint": self.record.rules_fingerprint,
            "development_periods": len(self.record.development_periods),
            "holdout_periods": len(self.record.holdout_periods),
            "forward_periods_completed": len(self.record.forward_periods),
            "forward_periods_required": FORWARD_MIN_PERIODS,
            "checks": dict(self.decision.checks),
            "failed_checks": list(self.decision.failed_checks),
            "metrics": metrics,
        }


def build_ticket_evidence(
    *,
    epoch: PolicyEpoch,
    current_rules_fingerprint: str,
    development_periods: Sequence[str],
    holdout_periods: Sequence[str],
    settlements: Sequence[Mapping[str, Any]],
) -> TicketEvidence:
    ordered = tuple(sorted(settlements, key=lambda row: int(str(row["period"]))))
    metrics = _matched_metrics(ordered)
    record = EvidenceRecord(
        policy_id=POLICY_ID,
        null_id=NULL_ID,
        candidate_count=CANDIDATE_COUNT,
        development_periods=tuple(map(str, development_periods)),
        holdout_periods=tuple(map(str, holdout_periods)),
        forward_periods=tuple(str(row["period"]) for row in ordered),
        rules_frozen_at=epoch.rules_frozen_at,
        metrics=metrics,
        rules_fingerprint=epoch.rules_fingerprint,
        current_rules_fingerprint=current_rules_fingerprint,
    )
    return TicketEvidence(record=record, decision=evaluate_with_details(record))


def _matched_metrics(rows: Sequence[Mapping[str, Any]]) -> MatchedNullResult:
    return matched_ticket_metrics(NULL_ID, TICKET_SPEC, rows, draw_size=KENO8_DRAW_SIZE)
