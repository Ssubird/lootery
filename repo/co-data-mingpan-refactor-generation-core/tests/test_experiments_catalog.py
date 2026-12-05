"""Tests for the declarative experiment catalog + runner (改造计划 B5).

The headline guarantee: the catalog/runner preserve command arguments while pinning
execution to the worker's Python interpreter. Adding an experiment needs only a new
ExperimentSpec — runner stays generic.
"""
from __future__ import annotations

import sys

import pytest

from co_data_mingpan.experiments_catalog import catalog, runner
from co_data_mingpan.experiments_catalog.catalog import ExperimentSpec

_OD = "data/runtime/runs/2026-01-01T00-00-00+00-00__x__deadbeef"

# The exact commands the catalog emits (output_dir = _OD).
_LEGACY_COMMANDS = {
    "data_update": ["python", "scripts/run_data_update.py"],
    "init_registry": ["python", "scripts/init_registry.py"],
    "predict": ["python", "scripts/run_live_gbm_forecast.py", "--output-dir", _OD],
    "retrain_verifier": [
        "python", "scripts/run_ticket_verifier_retrain.py",
        "--history", "data/raw/keno8_history.json", "--output-dir", _OD,
    ],
    "derivative_refresh": ["python", "scripts/run_derivative_refresh.py", "--output-dir", _OD],
    "refresh_mainline_derivatives": [
        "python", "scripts/run_mainline_derivative_refresh.py", "--output-dir", _OD,
    ],
    "full_refresh": ["python", "scripts/run_full_refresh.py", "--reuse-fresh-derivatives", "--output-dir", _OD],
    "analysis_refresh_with_model": [
        "python", "scripts/run_analysis_one_click_refresh.py",
        "--mode", "production_refresh_with_model", "--output-dir", _OD,
    ],
    "analysis_one_click_refresh": [
        "python", "scripts/run_analysis_one_click_refresh.py", "--mode", "production_refresh", "--output-dir", _OD,
    ],
    "analysis_research_refresh": [
        "python", "scripts/run_analysis_one_click_refresh.py", "--mode", "research_refresh", "--output-dir", _OD,
    ],
    "reconcile": ["python", "scripts/run_reconciliation.py", "--backfill"],
    # 多彩种『别的玩法』回测 — 新增 kind（非 legacy），命令仍走同一套声明式 runner。
    "multi_lottery_refresh": ["python", "scripts/run_multi_lottery.py", "--window", "100"],
    "forward_rule_refresh": ["python", "scripts/run_forward_rule_refresh.py", "--output-dir", _OD],
}
for _command in _LEGACY_COMMANDS.values():
    _command[0] = sys.executable


def test_catalog_covers_exactly_legacy_kinds() -> None:
    assert catalog.kinds() == frozenset(_LEGACY_COMMANDS)


@pytest.mark.parametrize("kind", sorted(_LEGACY_COMMANDS))
def test_build_command_preserves_legacy_args_with_current_python(kind: str) -> None:
    spec = catalog.spec_for(kind)
    assert spec is not None
    assert runner.build_command(spec, _OD) == _LEGACY_COMMANDS[kind]


def test_output_dir_whitelist_matches_writes_runs_dir() -> None:
    """The kinds that legacy enqueue gave an output_dir == specs with writes_runs_dir."""
    legacy_output_dir_kinds = {
        "predict", "retrain_verifier",
        "full_refresh", "derivative_refresh", "refresh_mainline_derivatives",
        "analysis_one_click_refresh", "analysis_refresh_with_model",
        "analysis_research_refresh", "forward_rule_refresh",
    }
    assert {s.kind for s in catalog.CATALOG if s.writes_runs_dir} == legacy_output_dir_kinds


def test_build_command_raises_without_output_dir_for_run_dir_specs() -> None:
    spec = catalog.spec_for("predict")
    with pytest.raises(RuntimeError, match="predict task missing output_dir"):
        runner.build_command(spec, None)


def test_build_command_ignores_output_dir_for_non_run_dir_specs() -> None:
    spec = catalog.spec_for("data_update")
    expected = [sys.executable, "scripts/run_data_update.py"]
    assert runner.build_command(spec, None) == expected
    assert runner.build_command(spec, _OD) == expected


def test_tier_map_derivation_matches_legacy() -> None:
    derived = {s.kind: s.tier for s in catalog.CATALOG if s.tier}
    assert derived == {
        "data_update": "T1", "predict": "T1",
        "retrain_verifier": "T2",
        "derivative_refresh": "T3", "refresh_mainline_derivatives": "T3",
        "init_registry": "T1",
    }


def test_retrain_and_lineage_channel_derivation() -> None:
    retrain = {s.kind: (s.channel, s.expect) for s in catalog.CATALOG if s.register == "retrain"}
    assert retrain == {
        "retrain_verifier": ("verifier_report", "ticket_verifier_report.json"),
    }
    lineage = {s.kind: s.channel for s in catalog.CATALOG if s.register == "lineage"}
    assert lineage == {
        "predict": "live_gbm_predict_run",
        "full_refresh": "full_refresh_run",
        "analysis_one_click_refresh": "analysis_one_click_refresh_run",
        "analysis_refresh_with_model": "analysis_one_click_refresh_run",
        "analysis_research_refresh": "analysis_research_refresh_run",
        "refresh_mainline_derivatives": "mainline_derivative_refresh_run",
        "multi_lottery_refresh": "multi_lottery_run",
        "forward_rule_refresh": "forward_rule_refresh_run",
    }


def test_full_refresh_has_extended_timeout() -> None:
    assert catalog.spec_for("full_refresh").timeout_sec == 5400
    assert catalog.spec_for("analysis_one_click_refresh").timeout_sec == 10800
    assert catalog.spec_for("predict").timeout_sec is None  # falls back to caller default


def test_only_explicit_research_tasks_stay_out_of_production() -> None:
    assert catalog.spec_for("analysis_research_refresh").enters_production is False
    assert catalog.spec_for("multi_lottery_refresh").enters_production is False
    assert catalog.spec_for("forward_rule_refresh").enters_production is False


def test_adding_experiment_only_needs_a_spec() -> None:
    """A brand-new experiment is fully runnable from a single ExperimentSpec —
    runner stays generic, no task_queue/worker edits (改造计划 B5)."""
    dummy = ExperimentSpec(
        kind="dummy_probe",
        title="Dummy",
        cmd=("python", "scripts/dummy_probe.py"),
        writes_runs_dir=True,
        tier="T1",
    )
    assert runner.build_command(dummy, _OD) == [
        sys.executable, "scripts/dummy_probe.py", "--output-dir", _OD,
    ]
