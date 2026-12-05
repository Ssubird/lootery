"""Evidence-gate record for the live GBM production hero ticket.

The hero is a five-number ticket, so it is audited through the *same*
``evidence_gate`` as the six-number seed policy — there is no parallel gate and
no softer bar for the production lane.

One consequence is load-bearing: a forward period only counts as evidence when
the artifact that produced it recorded the rules fingerprint it ran under.
Archived forecasts without that stamp are not attributable to any rule set, and
``evidence_gate`` is explicit that unknown must never be read as passing, so
they are excluded from ``forward_periods`` rather than credited to the current
rules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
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
from co_data_mingpan.evaluation.policy_forward_registry import fingerprint_files

ROOT = Path(__file__).resolve().parents[3]

POLICY_ID = "live_gbm_hero_v1"
NULL_ID = "matched_fixed_ticket_hypergeom_v1"
TICKET_SPEC = ConstraintSpec(universe_size=80, count=5, min_distance=1)
CANDIDATE_COUNT = 1

# The modules that decide which five numbers the hero ships. Declared as paths
# rather than imports so stamping the fingerprint into the forecast artifact
# cannot create an import cycle.
RULE_SOURCES: tuple[str, ...] = (
    "src/co_data_mingpan/domain/candidates.py",
    "src/co_data_mingpan/domain/features.py",
    "src/co_data_mingpan/domain/forward.py",
    "src/co_data_mingpan/domain/selection.py",
    "src/co_data_mingpan/evaluation/expanded_ticket_pool.py",
    "src/co_data_mingpan/predict/live_gbm_forecast.py",
    "src/co_data_mingpan/predict/pairwise_scoring.py",
    "src/co_data_mingpan/predict/pairwise_ticket_verifier.py",
    "src/co_data_mingpan/predict/ticket_feature_index.py",
)


def hero_rules_fingerprint() -> str:
    """Hash the rule sources, so unrelated commits do not reset forward evidence."""
    return fingerprint_files(tuple(ROOT / name for name in RULE_SOURCES), root=ROOT)


@dataclass(frozen=True)
class HeroSettlement:
    """One settled period of the hero ticket, attributed to the rules that made it."""

    period: str
    ticket: tuple[int, ...]
    actual: tuple[int, ...]
    rules_fingerprint: str

    @property
    def hits(self) -> int:
        return len(set(self.ticket) & set(self.actual))


@dataclass(frozen=True)
class HeroEvidence:
    record: EvidenceRecord
    decision: EvidenceDecision
    unattributed_periods: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        return {
            "policy_id": self.record.policy_id,
            "status": self.decision.status,
            "null_id": self.record.null_id,
            "candidate_count": self.record.candidate_count,
            "rules_fingerprint": self.record.rules_fingerprint,
            "forward_periods_completed": len(self.record.forward_periods),
            "forward_periods_required": FORWARD_MIN_PERIODS,
            "unattributed_periods": list(self.unattributed_periods),
            "checks": dict(self.decision.checks),
            "failed_checks": list(self.decision.failed_checks),
            "metrics": asdict(self.record.metrics),
        }


def build_hero_evidence(
    settlements: Sequence[HeroSettlement],
    rules_fingerprint: str,
    rules_frozen_at: str,
) -> HeroEvidence:
    """Gate the hero on the settled periods its current rules actually produced."""
    attributed = tuple(
        row for row in sorted(settlements, key=lambda row: int(row.period))
        if row.rules_fingerprint == rules_fingerprint
    )
    unattributed = tuple(
        row.period for row in settlements if row.rules_fingerprint != rules_fingerprint
    )
    record = EvidenceRecord(
        policy_id=POLICY_ID,
        null_id=NULL_ID,
        candidate_count=CANDIDATE_COUNT,
        development_periods=(),
        holdout_periods=(),
        forward_periods=tuple(row.period for row in attributed),
        rules_frozen_at=rules_frozen_at,
        metrics=_matched_metrics(attributed),
        rules_fingerprint=rules_fingerprint,
        current_rules_fingerprint=rules_fingerprint,
    )
    return HeroEvidence(
        record=record,
        decision=evaluate_with_details(record),
        unattributed_periods=unattributed,
    )


def _matched_metrics(settlements: Sequence[HeroSettlement]) -> MatchedNullResult:
    rows: list[Mapping[str, Any]] = [
        {"hits": row.hits, "actual": list(row.actual)} for row in settlements
    ]
    return matched_ticket_metrics(NULL_ID, TICKET_SPEC, rows, draw_size=KENO8_DRAW_SIZE)
