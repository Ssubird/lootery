"""Tests for src/co_data_mingpan/registry.py — Artifact Registry (Phase 0)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from co_data_mingpan import registry


def test_load_returns_empty_skeleton_when_missing(tmp_path: Path) -> None:
    p = tmp_path / "registry.json"
    reg = registry.load(p)
    assert reg["schema_version"] == registry.SCHEMA_VERSION
    assert reg["artifacts"] == []
    assert reg["promoted_by_channel"] == {}


def test_register_and_get_promoted(tmp_path: Path) -> None:
    p = tmp_path / "registry.json"
    art = registry.Artifact(
        artifact_id="v68_test",
        stage="stage40",
        channel="daily_decision",
        paths={"daily_decision": "reports/.../d.json"},
        metrics={"last120_hit4plus": 13},
        target_period="2026128",
    )
    saved = registry.register(art, promote=True, path=p)
    assert saved.promotion_status == "promoted"
    assert saved.created_at is not None

    fetched = registry.get_promoted("daily_decision", path=p)
    assert fetched is not None
    assert fetched.artifact_id == "v68_test"
    assert fetched.metrics["last120_hit4plus"] == 13


def test_register_replaces_existing_id(tmp_path: Path) -> None:
    p = tmp_path / "registry.json"
    a1 = registry.Artifact(
        artifact_id="v60_a", stage="stage37", channel="calibration", note="v1"
    )
    a2 = registry.Artifact(
        artifact_id="v60_a", stage="stage37", channel="calibration", note="v2"
    )
    registry.register(a1, path=p)
    registry.register(a2, path=p)
    all_arts = registry.list_all(path=p)
    matches = [a for a in all_arts if a.artifact_id == "v60_a"]
    assert len(matches) == 1
    assert matches[0].note == "v2"


def test_promote_existing_artifact(tmp_path: Path) -> None:
    p = tmp_path / "registry.json"
    art = registry.Artifact(artifact_id="v53_cad", stage="stage33", channel="cadence_report")
    registry.register(art, path=p)
    assert registry.get_promoted("cadence_report", path=p) is None
    registry.promote("v53_cad", "cadence_report", path=p)
    promoted = registry.get_promoted("cadence_report", path=p)
    assert promoted is not None
    assert promoted.artifact_id == "v53_cad"
    assert promoted.promotion_status == "promoted"


def test_reject_clears_promotion(tmp_path: Path) -> None:
    p = tmp_path / "registry.json"
    art = registry.Artifact(artifact_id="v66_pat", stage="stage38", channel="pattern_mining")
    registry.register(art, promote=True, path=p)
    assert registry.get_promoted("pattern_mining", path=p) is not None
    registry.reject("v66_pat", reason="lookahead_lift 0.89", path=p)
    assert registry.get_promoted("pattern_mining", path=p) is None
    fetched = registry.get_by_id("v66_pat", path=p)
    assert fetched is not None
    assert fetched.promotion_status == "rejected"
    assert "lookahead_lift" in fetched.note


def test_invalid_promotion_status_rejected() -> None:
    with pytest.raises(ValueError):
        registry.Artifact(
            artifact_id="x", stage="s", channel="c", promotion_status="bogus"
        )


def test_save_load_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "registry.json"
    art = registry.Artifact(
        artifact_id="v67_ver",
        stage="stage39",
        channel="verifier_report",
        paths={"report": "reports/x/y.json"},
        metrics={"verdict": "did_not_break_ceiling"},
        input_artifacts=("v66_pat",),
    )
    registry.register(art, promote=True, path=p)
    raw = json.loads(p.read_text(encoding="utf-8"))
    assert raw["promoted_by_channel"]["verifier_report"] == "v67_ver"
    assert raw["artifacts"][0]["input_artifacts"] == ["v66_pat"]
