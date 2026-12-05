from __future__ import annotations

from pathlib import Path

import pytest

from co_data_mingpan.experiments.fixed_lambda_source_weighting import (
    FIXED_LAMBDA,
    FORWARD_PERIODS,
    FixedLambdaForwardAudit,
    SourceObservation,
    exponentially_weighted_metric,
)


def observation(period: str) -> SourceObservation:
    return SourceObservation(period, {"mingpan": 2.0, "data": 3.0}, 2.5)


def test_fixed_lambda_registry_is_observation_only_and_append_only(tmp_path) -> None:
    audit = FixedLambdaForwardAudit(tmp_path / "forward.jsonl")
    first = audit.append(observation("2027001"))
    repeated = audit.append(observation("2027001"))

    assert first == repeated
    assert first["candidate"]["decay_lambda"] == FIXED_LAMBDA
    assert first["candidate"]["execution_mode"] == "shadow"
    assert first["candidate"]["evidence_status"] == "shadow"
    assert first["candidate"]["production_promotion_allowed"] is False
    assert first["sampling_unit"] == "period"


def test_fixed_lambda_registry_rejects_conflicting_period(tmp_path) -> None:
    audit = FixedLambdaForwardAudit(tmp_path / "forward.jsonl")
    audit.append(observation("2027001"))

    with pytest.raises(ValueError, match="different content"):
        audit.append(SourceObservation("2027001", {"mingpan": 9.0}, 2.5))


def test_fixed_lambda_status_never_promotes_after_120_periods(tmp_path) -> None:
    audit = FixedLambdaForwardAudit(tmp_path / "forward.jsonl")
    status = audit.status(tuple(str(2027000 + index) for index in range(1, FORWARD_PERIODS + 1)))

    assert status["ready_for_review"] is True
    assert status["decision"] == "observation_only"
    assert status["production_promotion_allowed"] is False


def test_weighting_rejects_any_unregistered_lambda() -> None:
    with pytest.raises(ValueError, match="only the preregistered"):
        exponentially_weighted_metric((1.0, 2.0), decay_lambda=0.9)


def test_fixed_lambda_audit_rejects_production_mode(tmp_path) -> None:
    with pytest.raises(ValueError, match="shadow-only"):
        FixedLambdaForwardAudit(tmp_path / "forward.jsonl", execution_mode="production")


def test_dynamic_weighting_is_not_imported_by_production_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    production_paths = (
        root / "src" / "co_data_mingpan" / "reports",
        root / "src" / "co_data_mingpan" / "predict",
        root / "webapp",
    )
    for directory in production_paths:
        for path in directory.rglob("*.py"):
            assert "fixed_lambda_source_weighting" not in path.read_text(encoding="utf-8")
