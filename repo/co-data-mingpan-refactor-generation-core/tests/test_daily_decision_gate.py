from __future__ import annotations

from pathlib import Path

from co_data_mingpan.config import load_config
from co_data_mingpan.fusion.three_lines import LineResult
from co_data_mingpan.reports.daily import combine_production_gate, daily_decision_gate


ROOT = Path(__file__).resolve().parents[1]


def line(key: str, calibration: dict[str, object]) -> LineResult:
    return LineResult(key, key, (1, 2, 3, 4, 5), {}, "test", calibration)


def evidence(producer: str = "native-v1") -> dict[str, object]:
    return {
        "train_ece": 0.01,
        "holdout_ece": 0.01,
        "brier_skill_score": 0.02,
        "producer_id": producer,
        "model_hash": "model-v1",
        "calibrator_hash": "cal-v1",
        "topk_paired_lift": 0.1,
        "recent_block_lifts": [0.1, 0.05],
        "target_period": "2027001",
        "trained_through": "2026365",
        "input_hash": "input-v1",
        "selection_independent": True,
        "probability_source": "score_surface",
    }


def test_daily_gate_requires_calibration_for_every_ticket_line() -> None:
    config = load_config(ROOT / "config" / "keno8.yaml")
    gate = daily_decision_gate((line("mingpan", evidence()), line("data", {})), config)
    assert gate["ticket_mode"] == "observation_only"
    assert "line_1_train_ece" in gate["calibration"]["failed_checks"]


def test_daily_gate_accepts_distinct_complete_line_identities() -> None:
    config = load_config(ROOT / "config" / "keno8.yaml")
    lines = (
        line("mingpan", evidence()),
        line("data", evidence("archive-v1")),
    )
    gate = daily_decision_gate(lines, config)
    assert "identities_complete" not in gate["calibration"]["failed_checks"]


def test_daily_gate_rejects_incomplete_identity() -> None:
    config = load_config(ROOT / "config" / "keno8.yaml")
    incomplete = evidence("archive-v1")
    incomplete.pop("calibrator_hash")
    gate = daily_decision_gate(
        (line("mingpan", evidence()), line("data", incomplete)),
        config,
    )
    assert gate["ticket_mode"] == "observation_only"
    assert "line_1_calibrator_hash" in gate["calibration"]["failed_checks"]


def enabled_calibration_gate() -> dict[str, object]:
    return {"ticket_mode": "ticket_output_enabled", "calibration": {"allowed": True}}


def test_production_gate_allows_only_promoted_fresh_enabled_output() -> None:
    gate = combine_production_gate(
        enabled_calibration_gate(),
        evidence_status="promoted",
        target_period="2027001",
        evidence_period="2027001",
    )
    assert gate["ticket_mode"] == "ticket_output_enabled"
    assert gate["failed_checks"] == []


def test_production_gate_blocks_promoted_observation_only() -> None:
    calibration = {"ticket_mode": "observation_only", "calibration": {"allowed": False}}
    gate = combine_production_gate(
        calibration,
        evidence_status="promoted",
        target_period="2027001",
        evidence_period="2027001",
    )
    assert gate["ticket_mode"] == "observation_only"
    assert "calibration_mode:observation_only" in gate["failed_checks"]


def test_production_gate_blocks_shadow_even_when_calibration_enabled() -> None:
    gate = combine_production_gate(
        enabled_calibration_gate(),
        evidence_status="shadow",
        target_period="2027001",
        evidence_period="2027001",
    )
    assert gate["ticket_mode"] == "observation_only"
    assert "evidence_status:shadow" in gate["failed_checks"]


def test_production_gate_blocks_period_mismatch() -> None:
    gate = combine_production_gate(
        enabled_calibration_gate(),
        evidence_status="promoted",
        target_period="2027002",
        evidence_period="2027001",
    )
    assert gate["ticket_mode"] == "observation_only"
    assert "period_mismatch" in gate["failed_checks"]
