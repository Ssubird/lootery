"""The live GBM hero is gated by the shared evidence gate, not by freshness."""

from __future__ import annotations

from co_data_mingpan.evaluation.evidence_gate import FORWARD_MIN_PERIODS
from co_data_mingpan.evaluation.live_gbm_evidence import (
    HeroSettlement,
    build_hero_evidence,
    hero_rules_fingerprint,
)

FINGERPRINT = "a" * 64
FROZEN_AT = "test-epoch"
DRAW = tuple(range(1, 21))


def settlement(period: str, ticket: tuple[int, ...], fingerprint: str = FINGERPRINT) -> HeroSettlement:
    return HeroSettlement(
        period=period,
        ticket=ticket,
        actual=DRAW,
        rules_fingerprint=fingerprint,
    )


def test_hero_short_of_forward_evidence_is_shadow_not_promoted() -> None:
    rows = [settlement(str(2026000 + index), (1, 2, 3, 4, 5)) for index in range(7)]

    evidence = build_hero_evidence(rows, FINGERPRINT, FROZEN_AT)

    assert evidence.decision.status == "shadow"
    assert evidence.decision.failed_checks == ("forward_min_periods",)
    assert evidence.payload()["forward_periods_completed"] == 7
    assert evidence.payload()["forward_periods_required"] == FORWARD_MIN_PERIODS


def test_periods_without_a_recorded_fingerprint_are_not_credited() -> None:
    rows = [
        settlement("2026001", (1, 2, 3, 4, 5)),
        settlement("2026002", (1, 2, 3, 4, 5), fingerprint=""),
        settlement("2026003", (1, 2, 3, 4, 5), fingerprint="b" * 64),
    ]

    evidence = build_hero_evidence(rows, FINGERPRINT, FROZEN_AT)

    assert evidence.record.forward_periods == ("2026001",)
    assert evidence.unattributed_periods == ("2026002", "2026003")


def test_no_settled_period_yields_a_pending_null_rather_than_an_invented_effect() -> None:
    evidence = build_hero_evidence((), FINGERPRINT, FROZEN_AT)
    metrics = evidence.record.metrics

    assert evidence.decision.status == "shadow"
    assert metrics.periods == 0
    assert metrics.observed_mean == 0.0
    assert metrics.matched_expected_mean == 1.25
    assert metrics.meta["status"] == "pending_forward"


def test_hero_hits_are_measured_against_the_matched_null() -> None:
    rows = [settlement("2026001", (1, 2, 3, 21, 22))]

    metrics = build_hero_evidence(rows, FINGERPRINT, FROZEN_AT).record.metrics

    assert metrics.periods == 1
    assert metrics.observed_mean == 3.0
    assert metrics.matched_expected_mean == 1.25


def test_rules_fingerprint_covers_the_ticket_deciding_sources() -> None:
    fingerprint = hero_rules_fingerprint()

    assert len(fingerprint) == 64
    assert fingerprint == hero_rules_fingerprint()
