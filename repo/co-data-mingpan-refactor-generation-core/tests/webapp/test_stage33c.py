"""Tests for Stage33c multi-window leaderboard (claude_方案 v7 Phase D)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments" / "stage33c_xuan5_objective_leaderboard"

spec = importlib.util.spec_from_file_location("stage33c_run", EXPERIMENT / "run.py")
stage33c = importlib.util.module_from_spec(spec)
sys.modules["stage33c_run"] = stage33c  # required for @dataclass under importlib loader
spec.loader.exec_module(stage33c)


def _write_history(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows), encoding="utf-8")


def _write_report(path: Path, decisions: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"decisions": decisions}), encoding="utf-8")


def test_wilson_lb_basic() -> None:
    lb = stage33c._wilson_lb(0, 100)
    assert lb == pytest.approx(0.0, abs=0.05)
    lb = stage33c._wilson_lb(50, 100)
    assert 0.35 < lb < 0.50


def test_ticket_hits_intersection() -> None:
    assert stage33c._ticket_hits([1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 11, 12]) == 5
    assert stage33c._ticket_hits([1, 2, 3, 4, 5], [11, 12, 13]) == 0


def test_net_profit_xuan5() -> None:
    # Uses canonical PAYOUT_TABLES (stake 2): 1000 / 21 / 3 for hit5/4/3
    # 2025-12-30 新规: xuan5 中 4 = 21 元 (旧规 20)
    assert stage33c._net_profit(5) == 1000 - 2
    assert stage33c._net_profit(4) == 21 - 2
    assert stage33c._net_profit(3) == 3 - 2
    assert stage33c._net_profit(2) == -2


def test_drawdown_monotonic() -> None:
    # Three losses in a row → drawdown = 6
    assert stage33c._drawdown([-2, -2, -2]) == 6.0
    # Win then loss
    assert stage33c._drawdown([100, -2, -2]) == 4.0


def test_per_window_settles_only_known_periods(tmp_path: Path) -> None:
    history = {"100": [1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35]}
    decisions = [
        {"period": "100", "ticket": [1, 2, 3, 4, 5]},
        {"period": "999", "ticket": [1, 2, 3, 4, 5]},  # not in history → ignored
    ]
    metrics = stage33c._per_window(decisions, history, 60)
    assert metrics["n"] == 1
    assert metrics["prefix5_hit4_count"] == 1
    assert metrics["hit5_count"] == 1


def test_run_end_to_end_single_backbone(tmp_path: Path) -> None:
    history_path = tmp_path / "history.json"
    _write_history(
        history_path,
        [{"period": str(p), "numbers": list(range(1, 21))} for p in range(100, 200)],
    )
    decisions = [{"period": str(p), "ticket": [1, 2, 3, 4, 5]} for p in range(100, 200)]
    report_path = tmp_path / "v67" / "report.json"
    _write_report(report_path, decisions)

    config = stage33c.Stage33cConfig(
        history_path=history_path,
        backbones=(stage33c.BackboneInput(label="test_backbone", report_path=report_path),),
        output_dir=tmp_path / "out",
    )
    payload = stage33c.run(config)
    assert payload["verdict"]["test_backbone"] == "promotion_candidate"
    # Ticket hits every period → high hit5 rate
    assert payload["leaderboard_last60"][0]["metrics"]["hit5_count"] == 60


def test_run_writes_artifacts(tmp_path: Path) -> None:
    history_path = tmp_path / "h.json"
    _write_history(history_path, [{"period": "100", "numbers": list(range(1, 21))}])
    report_path = tmp_path / "report.json"
    _write_report(report_path, [{"period": "100", "ticket": [1, 2, 3, 4, 5]}])
    out = tmp_path / "out"
    config = stage33c.Stage33cConfig(
        history_path=history_path,
        backbones=(stage33c.BackboneInput(label="b1", report_path=report_path),),
        output_dir=out,
    )
    stage33c.run(config)
    assert (out / "stage33c_leaderboard_report.json").exists()
    assert (out / "stage33c_leaderboard_summary.md").exists()
