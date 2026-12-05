from co_data_mingpan.anchor_pipeline.shadow_evidence_pipeline import (
    AnchorSet,
    SourcePools,
    anchor_confirmations,
    build_hedge_ticket,
    build_primary_ticket,
    evaluate_period,
    read_gate,
)

import pytest


def source_pools() -> SourcePools:
    return SourcePools(
        period="2026179",
        date="2026-07-08",
        source="unit",
        fusion_pool12=(54, 27, 39, 16, 30, 12, 11, 44, 2, 33, 63, 9),
        fusion_pick5=(54, 27, 39, 16, 30),
        mingpan_pool12=(10, 12, 13, 29, 32, 43, 49, 53, 59, 69, 72, 80),
        data_pool12=(33, 39, 61, 54, 16, 30, 27, 44, 76, 20, 8, 38),
        residual_pick5=(11, 61, 16, 28, 10),
        residual_pool12=(11, 61, 16, 28, 10, 62, 27, 33, 44, 30, 29, 31),
    )


def test_builds_center_primary_and_neighbor_hedge() -> None:
    pools = source_pools()
    anchors = (11, 16)

    primary, candidates = build_primary_ticket(pools, anchors)
    confirmations = anchor_confirmations(pools, anchors, primary)
    hedge = build_hedge_ticket(primary, anchors, confirmations)

    assert primary == (11, 12, 16, 33, 44)
    assert hedge == (10, 12, 15, 33, 44)
    assert [row.level for row in confirmations] == ["medium", "high"]
    assert [row.hedge_number for row in confirmations] == [10, 15]
    assert [row.number for row in candidates if row.selected] == [12, 44, 33]


def test_no_longer_hard_bans_anchor_neighbors() -> None:
    pools = SourcePools(
        period="2026175",
        date="2026-07-04",
        source="unit",
        fusion_pool12=(11, 27, 30, 9, 61, 54, 8, 12, 33, 16, 69, 39),
        fusion_pick5=(11, 27, 30, 9, 61),
        mingpan_pool12=(12, 21, 27, 57, 9, 54, 11, 13, 7, 63, 69, 53),
        data_pool12=(33, 30, 2, 61, 8, 31, 39, 16, 11, 24, 66, 25),
        residual_pick5=(27, 10, 2, 8, 61),
        residual_pool12=(27, 10, 2, 8, 61, 16, 54, 12, 63, 62, 71, 77),
    )

    ticket, candidates = build_primary_ticket(pools, (9, 27))

    assert ticket == (8, 9, 16, 27, 33)
    assert [row.number for row in candidates if row.selected] == [8, 33, 16]


def test_evaluates_both_tickets_and_anchor_regions() -> None:
    pools = source_pools()
    anchors = AnchorSet("2026179", (11, 16), "focused_blend_spread")
    actual = {1, 10, 12, 13, 14, 15, 19, 27, 29, 32, 40, 43, 49, 53, 59, 62, 69, 72, 73, 80}

    row = evaluate_period(pools, anchors, actual)

    assert row["primary_copy_text"] == "11-12-16-33-44"
    assert row["hedge_copy_text"] == "10-12-15-33-44"
    assert row["primary_hits"] == 1
    assert row["hedge_hits"] == 3
    assert row["pair_union_hits"] == 3
    assert row["anchor_region_hits"] == 2


def test_shadow_gate_cannot_enable_ticket_output() -> None:
    daily = {
        "target": {"period": "2027001"},
        "decision_gate": {"ticket_mode": "ticket_output_enabled", "calibration": {}},
    }
    gate = read_gate(daily, evidence_status="shadow", evidence_period="2027001")

    assert gate.ticket_mode == "observation_only"
    assert gate.evidence_status == "shadow"
    assert gate.period_matches


def test_gate_rejects_missing_ticket_mode() -> None:
    daily = {"target": {"period": "2027001"}, "decision_gate": {}}

    with pytest.raises(ValueError, match="missing ticket_mode"):
        read_gate(daily, evidence_status="shadow", evidence_period="2027001")
