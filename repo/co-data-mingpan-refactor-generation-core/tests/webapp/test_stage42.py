"""Tests for Stage42 set-level ticket model (claude_方案 v7 Phase J)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments" / "stage42_set_ticket_model"

spec = importlib.util.spec_from_file_location("stage42_run", EXPERIMENT / "run.py")
stage42 = importlib.util.module_from_spec(spec)
sys.modules["stage42_run"] = stage42
spec.loader.exec_module(stage42)


def test_ticket_features_shape() -> None:
    freq = np.full(81, 0.25)
    feats = stage42._ticket_features([1, 2, 3, 4, 5], 0.5, freq)
    assert feats.shape == (13,)
    assert feats[0] == 1  # min
    assert feats[1] == 5  # max


def test_ticket_features_rejects_wrong_size() -> None:
    freq = np.full(81, 0.25)
    with pytest.raises(ValueError):
        stage42._ticket_features([1, 2, 3], 0.5, freq)


def test_hit4_plus_label() -> None:
    actual = {1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35}
    assert stage42._hit4_plus_label([1, 2, 3, 4, 5], actual) == 1
    assert stage42._hit4_plus_label([1, 2, 3, 4, 50], actual) == 1  # 4 hits
    assert stage42._hit4_plus_label([1, 2, 3, 50, 51], actual) == 0


def test_number_freq_history_is_causal() -> None:
    history = [
        ("100", {1, 2, 3}),
        ("101", {1, 2, 3}),
    ]
    freq = stage42._build_number_freq_history(history)
    # At period 100, we've seen 0 periods → all zeros
    assert freq["100"][1] == 0.0
    # At period 101, we've seen 1 period (the 100 draw) → 1.0 for nums in {1,2,3}
    assert freq["101"][1] == 1.0
    assert freq["101"][50] == 0.0


def test_build_dataset_skips_missing_periods(tmp_path: Path) -> None:
    history = [("100", {1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35})]
    decisions = [
        {"period": "100", "top_k": [{"ticket": [1, 2, 3, 4, 5], "score": 0.1}]},
        {"period": "999", "top_k": [{"ticket": [1, 2, 3, 4, 5], "score": 0.1}]},  # not in history
    ]
    X, y, periods = stage42._build_dataset(decisions, history)
    assert X.shape[0] == 1
    assert y[0] == 1
    assert periods[0] == "100"


def test_evaluate_lift_when_top_perfectly_correlates() -> None:
    # Fake classifier where proba == y → top decile = all hits
    class _F:
        def predict_proba(self, X):
            return np.column_stack([1 - X[:, 0], X[:, 0]])
    X = np.array([[float(i / 10)] for i in range(10)])
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    metrics = stage42._evaluate(_F(), X, y, [str(i) for i in range(10)])
    assert metrics["lift_top_decile"] > 1.0


def test_run_end_to_end(tmp_path: Path) -> None:
    history_path = tmp_path / "h.json"
    history = []
    for p in range(100, 200):
        # Alternate "hot" draws to give the model some signal
        if p % 2 == 0:
            nums = list(range(1, 21))
        else:
            nums = list(range(20, 40))
        history.append({"period": str(p), "numbers": nums})
    history_path.write_text(json.dumps(history), encoding="utf-8")

    decisions = []
    for p in range(100, 200):
        # 5 candidates per period, some overlap with the alternating pattern
        candidates = [
            {"ticket": [1, 2, 3, 4, 5], "score": 0.5},
            {"ticket": [21, 22, 23, 24, 25], "score": 0.4},
            {"ticket": [40, 41, 42, 43, 44], "score": 0.3},
            {"ticket": [50, 51, 52, 53, 54], "score": 0.2},
            {"ticket": [60, 61, 62, 63, 64], "score": 0.1},
        ]
        decisions.append({"period": str(p), "top_k": candidates})
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps({"decisions": decisions}), encoding="utf-8")

    cfg = stage42.Stage42Config(
        history_path=history_path,
        base_report_path=base_path,
        output_dir=tmp_path / "out",
        n_estimators=50,
    )
    payload = stage42.run(cfg)
    assert payload["verdict"] in {"shadow_candidate", "research_with_signal", "research_no_signal"}
    assert (tmp_path / "out" / "stage42_set_ticket_model_report.json").exists()
    assert payload["n_train_rows"] > 0
    assert payload["n_test_rows"] > 0
