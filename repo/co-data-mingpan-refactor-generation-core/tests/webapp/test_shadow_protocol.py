"""Tests for Shadow Mode Promotion Protocol (claude_方案 v7 Phase H)."""
from __future__ import annotations

from pathlib import Path

import pytest

from co_data_mingpan import registry


def test_add_shadow_candidate(tmp_path: Path) -> None:
    p = tmp_path / "reg.json"
    cand = registry.add_shadow_candidate(
        candidate_id="stage41_pairwise_v4_20260520",
        stage="stage41_verifier_v4_embargo",
        first_shadow_period="2026129",
        note="initial",
        path=p,
    )
    assert cand["status"] == "shadow"
    assert cand["shadow_period_count"] == 0
    listed = registry.list_shadow_candidates(p)
    assert len(listed) == 1
    assert listed[0]["candidate_id"] == "stage41_pairwise_v4_20260520"


def test_increment_shadow_period(tmp_path: Path) -> None:
    p = tmp_path / "reg.json"
    registry.add_shadow_candidate(
        candidate_id="x",
        stage="s",
        first_shadow_period="100",
        path=p,
    )
    updated = registry.increment_shadow_period(
        "x", "101", metrics={"block5_wilson_lb": 0.25, "roi_no5": -0.05}, path=p
    )
    assert updated["shadow_period_count"] == 1
    assert updated["last_observed_period"] == "101"
    assert updated["metrics_observed"]["block5_wilson_lb"] == 0.25


def test_check_promotion_gate_not_ready(tmp_path: Path) -> None:
    p = tmp_path / "reg.json"
    registry.add_shadow_candidate(
        candidate_id="x",
        stage="s",
        first_shadow_period="100",
        path=p,
    )
    gate = registry.check_promotion_gate("x", path=p)
    assert gate["ready_for_promotion"] is False
    # min_shadow_periods fails since count = 0
    periods_check = next(c for c in gate["checks"] if c["criterion"] == "min_shadow_periods")
    assert periods_check["passed"] is False


def test_check_promotion_gate_ready(tmp_path: Path) -> None:
    p = tmp_path / "reg.json"
    registry.add_shadow_candidate(
        candidate_id="x",
        stage="s",
        first_shadow_period="100",
        path=p,
    )
    # Simulate 25 periods of solid metrics
    for i in range(25):
        registry.increment_shadow_period(
            "x",
            str(101 + i),
            metrics={
                "block5_wilson_lb": 0.20,
                "roi_no5": -0.05,
                "drawdown_roi": 0.30,
                "stage26_adj_p": 0.15,
            },
            path=p,
        )
    gate = registry.check_promotion_gate("x", path=p)
    assert gate["ready_for_promotion"] is True
    assert gate["shadow_period_count"] == 25


def test_check_promotion_gate_blocks_high_drawdown(tmp_path: Path) -> None:
    p = tmp_path / "reg.json"
    registry.add_shadow_candidate(candidate_id="x", stage="s", first_shadow_period="100", path=p)
    for _ in range(25):
        registry.increment_shadow_period(
            "x", "101",
            metrics={"block5_wilson_lb": 0.20, "roi_no5": -0.05, "drawdown_roi": 0.50},  # > 0.35
            path=p,
        )
    gate = registry.check_promotion_gate("x", path=p)
    assert gate["ready_for_promotion"] is False
    dd_check = next(c for c in gate["checks"] if c["criterion"] == "drawdown_roi_max")
    assert dd_check["passed"] is False


def test_increment_unknown_candidate_raises(tmp_path: Path) -> None:
    p = tmp_path / "reg.json"
    with pytest.raises(KeyError):
        registry.increment_shadow_period("missing", "100", path=p)


def test_add_replaces_existing_candidate(tmp_path: Path) -> None:
    p = tmp_path / "reg.json"
    registry.add_shadow_candidate(candidate_id="x", stage="s1", first_shadow_period="100", path=p)
    registry.increment_shadow_period("x", "101", path=p)
    # Re-adding resets count
    cand = registry.add_shadow_candidate(candidate_id="x", stage="s2", first_shadow_period="200", path=p)
    assert cand["shadow_period_count"] == 0
    assert cand["stage"] == "s2"
