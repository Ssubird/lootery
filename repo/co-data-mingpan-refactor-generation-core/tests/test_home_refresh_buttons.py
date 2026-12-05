"""Regression guards for the home-page refresh buttons.

These lock in three fixes to ``scripts/run_full_refresh.py`` and
``scripts/run_analysis_one_click_refresh.py`` that decided whether the three
buttons on the home page could complete at all.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _load(name: str, filename: str):
    for path in (ROOT / "src", ROOT):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Register before exec: these scripts use ``from __future__ import annotations``
    # plus dataclasses, and dataclasses resolves string annotations via sys.modules.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def full_refresh():
    return _load("_verify_run_full_refresh", "run_full_refresh.py")


@pytest.fixture(scope="module")
def analysis_refresh():
    return _load("_verify_run_analysis_refresh", "run_analysis_one_click_refresh.py")


def test_bootstrap_runs_when_supply_pointer_is_missing(full_refresh, tmp_path, monkeypatch) -> None:
    """No pointer => bootstrap, regardless of settlement state.

    ``update_settlement`` hard-requires pointers/policy_rows.json, which the later
    derivative_refresh step produces. Refusing to bootstrap merely because a frozen
    forecast existed made the pipeline unrecoverable.
    """
    pointers = tmp_path / "pointers"
    pointers.mkdir()
    state = tmp_path / "state"
    (state / "forecasts").mkdir(parents=True)
    (state / "forecasts" / "2026281.json").write_text(json.dumps({"period": "2026281"}), encoding="utf-8")
    monkeypatch.setattr(full_refresh, "POINTER_DIR", pointers)
    monkeypatch.setattr(full_refresh, "SETTLEMENT_STATE_DIR", state)
    assert full_refresh._can_bootstrap_derivatives() is True


def test_bootstrap_is_skipped_when_pointer_exists(full_refresh, tmp_path, monkeypatch) -> None:
    pointers = tmp_path / "pointers"
    pointers.mkdir()
    (pointers / "policy_rows.json").write_text("{}", encoding="utf-8")
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setattr(full_refresh, "POINTER_DIR", pointers)
    monkeypatch.setattr(full_refresh, "SETTLEMENT_STATE_DIR", state)
    assert full_refresh._can_bootstrap_derivatives() is False


def test_bootstrap_runs_on_a_blank_checkout(full_refresh, tmp_path, monkeypatch) -> None:
    pointers = tmp_path / "pointers"
    pointers.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setattr(full_refresh, "POINTER_DIR", pointers)
    monkeypatch.setattr(full_refresh, "SETTLEMENT_STATE_DIR", state)
    assert full_refresh._can_bootstrap_derivatives() is True


def test_research_refresh_is_a_strict_mode(analysis_refresh) -> None:
    """A research refresh that produced nothing must not settle as a green task.

    It used to print {"ok": true} and exit 0 while two of three steps had
    exit_code 1, so the 研究证据 button looked healthy and refreshed nothing.
    """
    assert "research_refresh" in analysis_refresh.STRICT_MODES


def test_research_refresh_names_its_missing_prerequisite(analysis_refresh, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(analysis_refresh, "ROOT", tmp_path)
    hint = analysis_refresh._blocked_prerequisite_hint("research_refresh")
    assert hint is not None
    assert "deep_anchor_residual" in hint
    assert "run_deep_anchor_residual_experiment.py" in hint


def test_research_refresh_hint_is_quiet_when_prerequisite_present(analysis_refresh, tmp_path, monkeypatch) -> None:
    target = tmp_path / "reports" / "deep_anchor_residual"
    target.mkdir(parents=True)
    (target / "report.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(analysis_refresh, "ROOT", tmp_path)
    assert analysis_refresh._blocked_prerequisite_hint("research_refresh") is None


def test_production_modes_have_no_prerequisite_hint(analysis_refresh) -> None:
    assert analysis_refresh._blocked_prerequisite_hint("production_refresh") is None


def test_production_modes_still_route_through_full_refresh(analysis_refresh) -> None:
    for mode in ("production_refresh", "production_refresh_with_model"):
        steps = analysis_refresh.REFRESH_MODES[mode]
        names = [s.name for s in steps]
        # full_refresh must still be the required spine of every production mode
        assert "full_refresh" in names
        assert names[0] == "full_refresh"
        full = next(s for s in steps if s.name == "full_refresh")
        assert full.required is True
        assert full.script == "scripts/run_full_refresh.py"
        # the 双色球 step rides along but may never abort the Keno8 refresh
        if "ssq_antipopularity" in names:
            ssq = next(s for s in steps if s.name == "ssq_antipopularity")
            assert ssq.required is False
            assert ssq.failure_policy == "record-and-continue"
    with_model = analysis_refresh.REFRESH_MODES["production_refresh_with_model"][0]
    assert "--retrain-model" in with_model.extra_args
    without_model = analysis_refresh.REFRESH_MODES["production_refresh"][0]
    assert "--retrain-model" not in without_model.extra_args
