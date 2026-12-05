from __future__ import annotations

import json
from pathlib import Path

import pytest

from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.score_surface import ScoreSurface
from co_data_mingpan.sources.surface_calibration import MIN_CALIBRATION_PERIODS, RawLine
from co_data_mingpan.update_controller import UpdateController
from co_data_mingpan.update_registry import ForwardRegistry, SettlementProvenance

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64


def _scores(offset: int = 0) -> tuple[float, ...]:
    return tuple(float(((index + offset) % 80) + 1) for index in range(80))


def _actual(offset: int = 0) -> frozenset[int]:
    return frozenset(((index + offset) % 80) + 1 for index in range(20))


def _surface(period: str, source: str = "data_line") -> ScoreSurface:
    probabilities = tuple(0.25 for _ in range(80))
    return ScoreSurface(
        source=source,
        period=period,
        trained_through=str(int(period) - 1),
        model_hash=f"synthetic:{source}:v1",
        calibrator_id=f"isotonic:{source}:test",
        in_sample=False,
        raw_scores=_scores(int(period) % 80),
        probabilities=probabilities,
        uncertainty=tuple(0.01 for _ in range(80)),
        mass_before_projection=20.0,
    )


def _source(period: str, source: str = "data_line") -> NumberSource:
    return NumberSource.from_surface(_surface(period, source), family="native")


def _history(source: str = "data_line") -> list[RawLine]:
    return [
        RawLine(
            source=source,
            period=str(2026000 + index),
            order=index,
            scores=_scores(index),
            actual=_actual(index),
            model_hash=f"synthetic:{source}:v1",
        )
        for index in range(MIN_CALIBRATION_PERIODS - 1)
    ]


def _provenance() -> SettlementProvenance:
    return SettlementProvenance(
        evidence_result_sha256=SHA_A,
        surface_fingerprint=SHA_B,
        artifact_pointer_sha256=SHA_C,
    )


def _payload(period: str, marker: str = "one") -> dict[str, object]:
    return {
        "kind": "forward_registry",
        "period": period,
        "actual_numbers": list(range(1, 21)),
        "provenance": _provenance().as_dict(),
        "decision": {
            "fast_update": True,
            "medium_refit": False,
            "slow_retrain": False,
            "drift_score": 0.0,
            "reason": marker,
        },
    }


def test_provenance_requires_lowercase_sha256() -> None:
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        SettlementProvenance(SHA_A.upper(), SHA_B, SHA_C)


def test_registry_is_hash_chained_and_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "forward.jsonl"
    registry = ForwardRegistry(path)
    first = registry.append(_payload("2026200"))
    assert registry.append(_payload("2026200")) == first
    second = registry.append(_payload("2026201", marker="two"))

    assert second["previous_hash"] == first["record_hash"]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_registry_rejects_conflict_order_and_tampering(tmp_path: Path) -> None:
    path = tmp_path / "forward.jsonl"
    registry = ForwardRegistry(path)
    registry.append(_payload("2026200"))
    with pytest.raises(ValueError, match="different content"):
        registry.append(_payload("2026200", marker="changed"))
    with pytest.raises(ValueError, match="not later"):
        registry.append(_payload("2026199"))

    row = json.loads(path.read_text(encoding="utf-8"))
    row["decision"]["reason"] = "tampered"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        registry.record_for("2026200")


def test_controller_records_provenance_and_idempotent_retry(tmp_path: Path) -> None:
    period = "2026200"
    path = tmp_path / "forward.jsonl"
    controller = UpdateController(
        registry_path=path,
        calibration_history={"data_line": _history()},
        medium_drift_threshold=10.0,
    )
    source = _source(period)
    actual = _actual(7)

    decision = controller.on_settled_period(
        period,
        actual,
        [source],
        provenance=_provenance(),
    )
    retried = controller.on_settled_period(
        period,
        actual,
        [source],
        provenance=_provenance(),
    )

    assert retried == decision
    assert controller.history == (decision,)
    record = ForwardRegistry(path).record_for(period)
    assert record is not None
    assert record["provenance"] == _provenance().as_dict()
    assert len(record["calibrators"]) == 1


def test_controller_rejects_retry_with_different_provenance(tmp_path: Path) -> None:
    period = "2026200"
    controller = UpdateController(
        registry_path=tmp_path / "forward.jsonl",
        calibration_history={"data_line": _history()},
    )
    source = _source(period)
    actual = _actual(7)
    controller.on_settled_period(period, actual, [source], provenance=_provenance())
    changed = SettlementProvenance(SHA_D, SHA_B, SHA_C)

    with pytest.raises(ValueError, match="different provenance"):
        controller.on_settled_period(period, actual, [source], provenance=changed)


def test_controller_does_not_commit_memory_when_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    period = "2026200"
    controller = UpdateController(
        registry_path=tmp_path / "forward.jsonl",
        calibration_history={"data_line": _history()},
    )
    before = tuple(controller._calibration_train["data_line"])

    def fail_publish(payload: object) -> object:
        raise OSError("publish failed")

    monkeypatch.setattr(controller._registry, "append", fail_publish)
    with pytest.raises(OSError, match="publish failed"):
        controller.on_settled_period(
            period,
            _actual(7),
            [_source(period)],
            provenance=_provenance(),
        )

    assert controller.history == ()
    assert tuple(controller._calibration_train["data_line"]) == before
    assert controller._drift_ewma == 0.0


def test_controller_exposes_insufficient_calibration_history(tmp_path: Path) -> None:
    period = "2026200"
    controller = UpdateController(
        registry_path=tmp_path / "forward.jsonl",
        calibration_history={"data_line": _history()[:-1]},
    )

    with pytest.raises(ValueError, match=f"need at least {MIN_CALIBRATION_PERIODS}"):
        controller.on_settled_period(
            period,
            _actual(7),
            [_source(period)],
            provenance=_provenance(),
        )


def test_controller_restores_registry_count_for_medium_cadence(tmp_path: Path) -> None:
    path = tmp_path / "forward.jsonl"
    registry = ForwardRegistry(path)
    for index in range(31):
        registry.append(_payload(str(2026100 + index), marker=f"seed-{index}"))
    controller = UpdateController(
        registry_path=path,
        calibration_history={"data_line": _history()},
        medium_drift_threshold=10.0,
    )

    decision = controller.on_settled_period(
        "2027000",
        _actual(7),
        [_source("2027000")],
        provenance=_provenance(),
    )

    assert len(controller.history) == 32
    assert decision.medium_refit
    assert not decision.slow_retrain
    assert "medium_cadence:32" in decision.reason


def test_controller_marks_slow_cadence_as_challenger_only(tmp_path: Path) -> None:
    path = tmp_path / "forward.jsonl"
    registry = ForwardRegistry(path)
    for index in range(127):
        registry.append(_payload(str(2026100 + index), marker=f"seed-{index}"))
    controller = UpdateController(
        registry_path=path,
        calibration_history={"data_line": _history()},
        medium_drift_threshold=10.0,
    )

    decision = controller.on_settled_period(
        "2027000",
        _actual(7),
        [_source("2027000")],
        provenance=_provenance(),
    )

    assert decision.medium_refit
    assert decision.slow_retrain
    assert "slow_cadence:128" in decision.reason
    assert "challenger only" in decision.reason
