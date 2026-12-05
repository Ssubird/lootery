"""Tests for webapp.services.report_paths — registry-backed path resolver (改造计划 A5).

The resolver is the single source of truth that replaced the vXX directory literals
scattered across the overview services. These tests pin its MECHANISM on an isolated
registry (not live versions, which legitimately change when models are promoted):
relative paths join ROOT, absolute paths pass through, and an unpromoted channel or
missing key returns None explicitly — never a fabricated fallback path (诚实红线 G8).
"""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture()
def isolated_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    reg_path = tmp_path / "registry.json"
    from co_data_mingpan import registry
    monkeypatch.setattr(registry, "REGISTRY_PATH", reg_path)
    return registry


def _register(registry, artifact_id: str, channel: str, paths: dict) -> None:
    from co_data_mingpan.registry import Artifact
    registry.register(
        Artifact(artifact_id=artifact_id, stage="stageX", channel=channel, paths=paths),
        promote=True,
    )


def test_relative_path_is_root_joined(isolated_registry) -> None:
    from webapp.config import ROOT
    from webapp.services import report_paths
    _register(isolated_registry, "v9_rel", "chan_rel",
              {"report": "reports/experiments/v9_rel/r.json"})
    resolved = report_paths.promoted_report("chan_rel")
    assert resolved == ROOT / "reports" / "experiments" / "v9_rel" / "r.json"
    assert resolved.is_absolute()


def test_absolute_path_kept_as_is(isolated_registry, tmp_path) -> None:
    from webapp.services import report_paths
    abs_path = str(tmp_path / "abs_dir" / "r.json")
    _register(isolated_registry, "v9_abs", "chan_abs", {"report": abs_path})
    assert report_paths.promoted_report("chan_abs") == Path(abs_path)


def test_none_when_channel_not_promoted(isolated_registry) -> None:
    from webapp.services import report_paths
    assert report_paths.promoted_report("does_not_exist") is None


def test_none_when_key_absent(isolated_registry) -> None:
    from webapp.services import report_paths
    _register(isolated_registry, "v9_k", "chan_k", {"report": "x/y.json"})
    assert report_paths.promoted_report("chan_k", "missing_key") is None


def test_custom_key_resolves(isolated_registry) -> None:
    from webapp.config import ROOT
    from webapp.services import report_paths
    _register(isolated_registry, "v9_multi", "chan_multi",
              {"report": "a/r.json", "daily_decision": "a/d.json"})
    assert report_paths.promoted_report("chan_multi", "daily_decision") == ROOT / "a" / "d.json"


def test_stable_production_dirs_live_under_experiments() -> None:
    from webapp.config import EXPERIMENTS_DIR
    from webapp.services import report_paths
    for d in (report_paths.LIVE_FORECAST_DIR, report_paths.STAGE51_LATEST_DIR,
              report_paths.STAGE50_SWEEP_DIR):
        assert d.parent == EXPERIMENTS_DIR


def test_stage51_dir_falls_back_to_latest_constant(tmp_path, monkeypatch) -> None:
    """When neither _latest nor a dated dir exists, returns the _latest constant
    (a stable name) — never None, so callers get a concrete missing-report path."""
    from webapp.services import report_paths
    monkeypatch.setattr(report_paths, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(report_paths, "STAGE51_LATEST_DIR", tmp_path / "v86_stage51_buy_strategy_model_latest")
    assert report_paths.stage51_dir() == tmp_path / "v86_stage51_buy_strategy_model_latest"
