from __future__ import annotations

import json
from pathlib import Path

import pytest

from co_data_mingpan.evaluation.evidence_gate import FORWARD_MIN_PERIODS
from co_data_mingpan.evaluation.lockbox import LockboxPolicy, LockboxRegistry
from co_data_mingpan.evaluation.lockbox_gateway import load_research_history
from co_data_mingpan.evaluation.policy_forward_registry import PolicyForwardRegistry
from co_data_mingpan.evaluation.ticket_policy_evidence import build_ticket_evidence

SHA_A = "a" * 64
SHA_B = "b" * 64
COMMIT = "c" * 40


def _registry(root: Path, fingerprint: str = SHA_A) -> PolicyForwardRegistry:
    return PolicyForwardRegistry(
        root=root,
        policy_id="ticket_policy_seed6_v1",
        rules_fingerprint=fingerprint,
        rules_frozen_at=COMMIT,
    )


def test_policy_registry_is_predraw_idempotent_and_settles(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    forecast = registry.register_forecast("2027001", [1, 2, 3, 4, 5, 6])

    assert registry.register_forecast("2027001", [1, 2, 3, 4, 5, 6]) == forecast
    registry.settle({"2027001": set(range(1, 21))})

    settlement = registry.settled_records()[0]
    assert settlement["hits"] == 6
    assert settlement["forecast_record_hash"] == forecast["record_hash"]


def test_policy_registry_rejects_changed_same_period_forecast(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    registry.register_forecast("2027001", [1, 2, 3, 4, 5, 6])

    with pytest.raises(ValueError, match="different content"):
        registry.register_forecast("2027001", [1, 2, 3, 4, 5, 7])


def test_rule_fingerprint_change_starts_empty_epoch(tmp_path: Path) -> None:
    first = _registry(tmp_path, SHA_A)
    first.register_forecast("2027001", [1, 2, 3, 4, 5, 6])

    second = _registry(tmp_path, SHA_B)

    assert second.forecast_periods() == ()
    assert first.epoch.forecast_log.is_file()
    assert second.epoch.forecast_log != first.epoch.forecast_log


def test_evidence_gate_marks_inference_pending_before_forward_minimum(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    evidence = build_ticket_evidence(
        epoch=registry.epoch,
        current_rules_fingerprint=SHA_A,
        development_periods=("2026001",),
        holdout_periods=("2026900",),
        settlements=(),
    )

    assert evidence.decision.status == "shadow"
    assert evidence.decision.checks["forward_min_periods"] == "failed"
    assert evidence.decision.checks["bonferroni_survives"] == "pending"
    assert evidence.payload()["forward_periods_required"] == FORWARD_MIN_PERIODS


def test_research_history_excludes_lockbox_and_handles_zero_lockbox(tmp_path: Path) -> None:
    path = tmp_path / "history.json"
    rows = [
        {"period": str(2026000 + index), "numbers": list(range(1, 21))}
        for index in range(5)
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    research = load_research_history(
        path,
        experiment_id="test",
        audit_log=tmp_path / "audit.jsonl",
        last_n_periods=2,
    )

    assert research.development_periods == ("2026000", "2026001", "2026002")
    assert research.locked_periods == ("2026003", "2026004")
    unlocked = LockboxRegistry.from_periods(
        ("1", "2"),
        policy=LockboxPolicy(last_n_periods=0),
        audit_log=tmp_path / "zero.jsonl",
    )
    assert unlocked.locked_periods == frozenset()
