from __future__ import annotations

import json

import pytest

from co_data_mingpan.evaluation.lockbox import LockboxPolicy, LockboxRegistry


def registry(tmp_path, callers: frozenset[str] = frozenset()) -> LockboxRegistry:
    return LockboxRegistry.from_periods(
        ("1", "2", "3"),
        policy=LockboxPolicy(last_n_periods=2, unlocked_for=callers),
        audit_log=tmp_path / "audit.jsonl",
    )


def test_lockbox_read_requires_registered_experiment_identity(tmp_path) -> None:
    with pytest.raises(ValueError):
        registry(tmp_path).authorize_read(
            ("3",), caller="stage191", experiment_id="", commit_sha="sha", data_snapshot_sha="data", justification="final"
        )


def test_lockbox_read_audits_identity_and_rejects_unknown_caller(tmp_path) -> None:
    lockbox = registry(tmp_path)
    with pytest.raises(PermissionError):
        lockbox.authorize_read(
            ("3",),
            caller="stage191",
            experiment_id="exp-1",
            commit_sha="sha",
            data_snapshot_sha="data",
            justification="final evaluation",
        )
    row = json.loads((tmp_path / "audit.jsonl").read_text(encoding="utf-8"))
    assert row["experiment_id"] == "exp-1"
    assert row["allowed"] is False


def test_lockbox_read_allows_registered_caller(tmp_path) -> None:
    periods = registry(tmp_path, frozenset({"stage191"})).authorize_read(
        ("3",),
        caller="stage191",
        experiment_id="exp-1",
        commit_sha="sha",
        data_snapshot_sha="data",
        justification="final evaluation",
    )
    assert periods == ("3",)
