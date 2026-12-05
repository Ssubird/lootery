"""Tests for Stage41 verifier v4 + embargo 5 (claude_方案 v7 Phase G)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments" / "stage41_verifier_v4_embargo"

spec = importlib.util.spec_from_file_location("stage41_run", EXPERIMENT / "run.py")
stage41 = importlib.util.module_from_spec(spec)
sys.modules["stage41_run"] = stage41
spec.loader.exec_module(stage41)


def test_weights_v4_includes_cadence() -> None:
    assert "cadence_future5_success" in stage41.PREF_WEIGHTS_V4
    assert stage41.PREF_WEIGHTS_V4["cadence_future5_success"] == 0.15


def test_weights_sum_excluding_drawdown() -> None:
    # positive-weight items should sum to 0.90
    positives = sum(v for k, v in stage41.PREF_WEIGHTS_V4.items() if v > 0)
    assert positives == pytest.approx(0.90)


def test_embargo_violation_raised() -> None:
    # current=100, train_max=94 → OK (≤ current-6=94)
    stage41._enforce_embargo(94, 100)
    # train_max=95 means we'd consume a label only 5 periods before current
    with pytest.raises(stage41.EmbargoViolation):
        stage41._enforce_embargo(95, 100)


def test_cadence_label_finds_future_hit(tmp_path: Path) -> None:
    history = {
        "100": {1, 2, 3},
        "101": {1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35},  # ticket hits 5
        "102": {99, 99, 99},  # not in ticket
        "103": {99, 99, 99},
        "104": {99, 99, 99},
        "105": {99, 99, 99},
    }
    label = stage41._cadence_future5_label("100", history, [1, 2, 3, 4, 5])
    assert label == 1.0


def test_cadence_label_returns_zero_when_no_future(tmp_path: Path) -> None:
    history = {"100": {1, 2, 3}}
    label = stage41._cadence_future5_label("100", history, [1, 2, 3, 4, 5])
    assert label == 0.0


def test_score_v4_higher_when_cadence_label_set() -> None:
    actual = {1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35}
    ticket = [1, 2, 3, 4, 5]
    no_cadence, _ = stage41._score_v4(ticket, actual, cadence_label=0.0, roi_mean=0, roi_std=1)
    with_cadence, parts = stage41._score_v4(ticket, actual, cadence_label=1.0, roi_mean=0, roi_std=1)
    assert with_cadence > no_cadence
    assert parts["cadence_future5_success"] == 0.15


def test_run_writes_artifacts(tmp_path: Path) -> None:
    history_path = tmp_path / "h.json"
    rows = [{"period": str(p), "numbers": list(range(1, 21))} for p in range(100, 200)]
    history_path.write_text(json.dumps(rows), encoding="utf-8")
    base_path = tmp_path / "base.json"
    decisions = [
        {"period": str(p), "top_k": [{"ticket": [1, 2, 3, 4, 5], "source_layer": "x", "score": 0.5}]}
        for p in range(100, 195)
    ]
    base_path.write_text(json.dumps({"decisions": decisions}), encoding="utf-8")
    cfg = stage41.Stage41Config(
        history_path=history_path,
        base_report_path=base_path,
        current_period="199",
        output_dir=tmp_path / "out",
    )
    payload = stage41.run(cfg)
    assert payload["n_periods_scored"] > 0
    assert (tmp_path / "out" / "stage41_verifier_v4_report.json").exists()
    # train_max_label_period must be current_period - embargo - 1
    assert int(payload["config"]["train_max_label_period"]) == 193


def test_net_no_hit5_table() -> None:
    assert stage41._net_no_hit5(4) == 18.0
    assert stage41._net_no_hit5(3) == 1.0
    assert stage41._net_no_hit5(0) == -2.0
