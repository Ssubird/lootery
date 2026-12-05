"""Tests for Stage35c bounded residual adapter (claude_方案 v7 Phase F)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments" / "stage35c_bounded_residual_adapter"

spec = importlib.util.spec_from_file_location("stage35c_run", EXPERIMENT / "run.py")
stage35c = importlib.util.module_from_spec(spec)
sys.modules["stage35c_run"] = stage35c
spec.loader.exec_module(stage35c)


def test_clip_and_report_above_epsilon() -> None:
    base = {n: 0.0 for n in stage35c.NUMBERS}
    delta = {n: (0.5 if n <= 10 else -0.5 if n <= 20 else 0.0) for n in stage35c.NUMBERS}
    adjusted, stats = stage35c._clip_and_report(base, delta, epsilon=0.1)
    assert stats["num_clipped_positive"] == 10
    assert stats["num_clipped_negative"] == 10
    assert stats["max_abs_delta"] == pytest.approx(0.1)
    # Within-epsilon values pass through unchanged
    assert adjusted[21] == 0.0
    assert adjusted[1] == 0.1
    assert adjusted[11] == -0.1


def test_clip_and_report_below_epsilon_no_change() -> None:
    base = {n: 1.0 for n in stage35c.NUMBERS}
    delta = {n: 0.001 for n in stage35c.NUMBERS}
    adjusted, stats = stage35c._clip_and_report(base, delta, epsilon=0.1)
    assert stats["num_clipped_positive"] == 0
    assert stats["num_clipped_negative"] == 0


def test_base_ranking_from_top_k_dedupes() -> None:
    top_k = [
        {"ticket": [1, 2, 3, 4, 5]},
        {"ticket": [4, 5, 6, 7, 8]},  # 4,5 already seen
    ]
    ranking = stage35c._base_ranking_from_top_k(top_k)
    assert ranking[:8] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert len(ranking) == 80  # padded


def test_ema_under_score_is_causal(tmp_path: Path) -> None:
    """The delta at period P must use only history < P."""
    history = [
        ("100", [1, 2, 3]),
        ("101", [1, 4, 5]),
    ]
    deltas = stage35c._ema_under_score(history, decay=0.9)
    # Snapshot at period "100" is the BEFORE state — all zeros
    assert deltas["100"][1] == 0.0
    # Snapshot at "101" includes the update from "100"
    assert deltas["101"][1] != 0.0


def test_run_writes_artifacts(tmp_path: Path) -> None:
    history_path = tmp_path / "h.json"
    history_path.write_text(
        json.dumps([{"period": str(p), "numbers": list(range(1, 21))} for p in range(100, 150)]),
        encoding="utf-8",
    )
    decisions = [
        {"period": str(p), "top_k": [{"ticket": [1, 2, 3, 4, 5]}]}
        for p in range(100, 150)
    ]
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps({"decisions": decisions}), encoding="utf-8")
    cfg = stage35c.Stage35cConfig(
        base_report_path=base_path,
        history_path=history_path,
        output_dir=tmp_path / "out",
        epsilons=(0.01, 0.05),
    )
    payload = stage35c.run(cfg)
    assert payload["n_periods"] > 0
    assert "0.01" in payload["per_epsilon_summary"]
    assert "0.05" in payload["per_epsilon_summary"]
    assert (tmp_path / "out" / "stage35c_bounded_residual_report.json").exists()


def test_top_k_diff_counts() -> None:
    base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    adapted = [1, 2, 3, 11, 12, 6, 7, 8, 9, 10]
    diff = stage35c._top_k_diff(base, adapted, 10)
    assert diff["intersection"] == 8
    assert diff["added"] == 2  # 11, 12
    assert diff["removed"] == 2  # 4, 5
