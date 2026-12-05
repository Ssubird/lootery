"""Tests for Stage48 BOCPD."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "stage48_bocpd_run",
    ROOT / "experiments" / "stage48_bocpd_regime_gate" / "run.py",
)
_module = importlib.util.module_from_spec(_spec)
sys.modules["stage48_bocpd_run"] = _module
assert _spec.loader is not None
_spec.loader.exec_module(_module)

BOCPDConfig = _module.BOCPDConfig
build_observed = _module.build_observed
build_observed_entropy = _module.build_observed_entropy
detect_changepoints = _module.detect_changepoints
overlap_rate = _module.overlap_rate
run = _module.run
run_bocpd = _module.run_bocpd
run_bocpd_gaussian = _module.run_bocpd_gaussian


def test_overlap_rate_basic() -> None:
    assert overlap_rate({1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}, draw_size=5) == 1.0
    assert overlap_rate({1, 2, 3}, {4, 5, 6}, draw_size=3) == 0.0
    assert overlap_rate({1, 2, 3, 4}, {3, 4, 5, 6}, draw_size=4) == 0.5


def test_build_observed_skips_first_period() -> None:
    history = [
        {"period": "2026001", "numbers": [1, 2, 3]},
        {"period": "2026002", "numbers": [1, 2, 4]},
        {"period": "2026003", "numbers": [5, 6, 7]},
    ]
    periods, observed = build_observed(history)
    assert periods == ["2026002", "2026003"]
    assert len(observed) == 2


def test_build_observed_sorts_by_period() -> None:
    history = [
        {"period": "2026003", "numbers": [5, 6, 7]},
        {"period": "2026001", "numbers": [1, 2, 3]},
        {"period": "2026002", "numbers": [1, 2, 4]},
    ]
    periods, _ = build_observed(history)
    assert periods == ["2026002", "2026003"]


def test_run_bocpd_returns_matching_lengths(tmp_path: Path) -> None:
    config = BOCPDConfig(history_path=tmp_path / "fake", output_dir=tmp_path / "out")
    observed = [0.25, 0.30, 0.20, 0.25, 0.30]
    cp, rl = run_bocpd(observed, config)
    assert len(cp) == len(observed)
    assert len(rl) == len(observed)
    assert all(0.0 <= prob <= 1.0 for prob in cp)
    assert all(value >= 0.0 for value in rl)


def test_run_bocpd_first_changepoint_prob_equals_hazard(tmp_path: Path) -> None:
    config = BOCPDConfig(history_path=tmp_path / "fake", output_dir=tmp_path / "out", hazard_lambda=10.0)
    observed = [0.5]
    cp, _ = run_bocpd(observed, config)
    assert abs(cp[0] - 0.1) < 1e-9


def test_detect_changepoints_filters_by_threshold() -> None:
    periods = ["A", "B", "C", "D"]
    probs = [0.1, 0.35, 0.05, 0.50]
    events = detect_changepoints(periods, probs, threshold=0.30)
    assert [e["period"] for e in events] == ["B", "D"]


def test_run_end_to_end_writes_artifacts(tmp_path: Path) -> None:
    history = [{"period": f"20{idx:05d}", "numbers": list(range(idx % 5, idx % 5 + 20))} for idx in range(1, 31)]
    history_path = tmp_path / "hist.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")
    output_dir = tmp_path / "out"
    config = BOCPDConfig(history_path=history_path, output_dir=output_dir, max_run_length=30)
    payload = run(config)
    assert payload["stage"] == "stage48_bocpd_regime_gate"
    assert payload["summary"]["total_periods"] == 29
    assert (output_dir / "stage48_bocpd_report.json").exists()
    assert (output_dir / "stage48_bocpd_per_period.json").exists()
    assert (output_dir / "stage48_bocpd_summary.md").exists()
    per_period = json.loads((output_dir / "stage48_bocpd_per_period.json").read_text(encoding="utf-8"))
    assert len(per_period) == 29
    assert all(0.0 <= row["changepoint_prob"] <= 1.0 for row in per_period)


def test_run_bocpd_constant_input_low_cp_prob(tmp_path: Path) -> None:
    config = BOCPDConfig(history_path=tmp_path / "fake", output_dir=tmp_path / "out", hazard_lambda=50.0)
    observed = [0.25] * 100
    cp, _ = run_bocpd(observed, config)
    assert max(cp[10:]) < 0.05


def test_build_observed_entropy_skips_first_window(tmp_path: Path) -> None:
    history = [
        {"period": f"2026{idx:03d}", "numbers": list(range(1, 21))}
        for idx in range(1, 31)
    ]
    periods, observed = build_observed_entropy(history, window=10)
    assert len(periods) == 20
    assert all(0.0 <= v <= 1.0 for v in observed)


def test_build_observed_entropy_uniform_draws_max_entropy(tmp_path: Path) -> None:
    import random
    rng = random.Random(42)
    history = []
    for idx in range(1, 101):
        history.append({"period": f"2026{idx:03d}", "numbers": sorted(rng.sample(range(1, 81), 20))})
    _, observed = build_observed_entropy(history, window=50)
    assert max(observed) <= 1.0001
    assert min(observed) > 0.9


def test_run_bocpd_gaussian_first_step_finite(tmp_path: Path) -> None:
    config = BOCPDConfig(
        history_path=tmp_path / "fake", output_dir=tmp_path / "out",
        observation_model="gaussian", hazard_lambda=20.0,
    )
    cp, rl = run_bocpd_gaussian([0.5, 0.5, 0.5, 0.5, 0.5], config)
    assert len(cp) == 5
    assert all(0.0 <= p <= 1.0 for p in cp)
    assert all(value >= 0.0 for value in rl)


def test_run_bocpd_gaussian_spike_increases_cp_prob(tmp_path: Path) -> None:
    """Insert an obvious outlier and confirm cp_prob spikes."""
    config = BOCPDConfig(
        history_path=tmp_path / "fake", output_dir=tmp_path / "out",
        observation_model="gaussian", hazard_lambda=100.0,
    )
    observed = [0.50] * 50 + [0.05] + [0.50] * 30
    cp, _ = run_bocpd_gaussian(observed, config)
    assert cp[50] > cp[40]


def test_run_dispatches_by_observation_model(tmp_path: Path) -> None:
    history = [{"period": f"2026{idx:03d}", "numbers": list(range(1, 21))} for idx in range(1, 21)]
    history_path = tmp_path / "hist.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")
    config_gaussian = BOCPDConfig(
        history_path=history_path, output_dir=tmp_path / "out_gauss",
        observation_model="gaussian", feature="overlap", max_run_length=10,
    )
    payload = run(config_gaussian)
    assert payload["config"]["observation_model"] == "gaussian"
    assert payload["config"]["feature"] == "overlap"


def test_run_dispatches_by_feature(tmp_path: Path) -> None:
    history = [{"period": f"2026{idx:03d}", "numbers": list(range(1, 21))} for idx in range(1, 41)]
    history_path = tmp_path / "hist.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")
    config_entropy = BOCPDConfig(
        history_path=history_path, output_dir=tmp_path / "out_entropy",
        feature="entropy_rolling", observation_model="gaussian",
        entropy_window=10, max_run_length=10,
    )
    payload = run(config_entropy)
    assert payload["config"]["feature"] == "entropy_rolling"
    assert payload["summary"]["total_periods"] == 30
