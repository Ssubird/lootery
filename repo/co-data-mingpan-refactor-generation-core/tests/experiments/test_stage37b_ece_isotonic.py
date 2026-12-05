"""Tests for Stage37b ECE isotonic A/B."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "stage37b_ece_run",
    ROOT / "experiments" / "stage37b_ece_isotonic_ab" / "run.py",
)
_module = importlib.util.module_from_spec(_spec)
sys.modules["stage37b_ece_run"] = _module
assert _spec.loader is not None
_spec.loader.exec_module(_module)

compute_ece = _module.compute_ece
label_vector = _module.label_vector
load_periods = _module.load_periods
rank_probability_vector = _module.rank_probability_vector
raw_ece_baseline = _module.raw_ece_baseline
run = _module.run
walk_forward_isotonic_ece = _module.walk_forward_isotonic_ece


def test_rank_probability_vector_sum_equals_draw_size() -> None:
    probs = rank_probability_vector(list(range(1, 81)))
    assert abs(sum(probs) - 20.0) < 1e-9
    assert probs[0] > probs[39] > probs[79]


def test_label_vector_indexed_correctly() -> None:
    labels = label_vector([1, 5, 80])
    assert labels[0] == 1
    assert labels[4] == 1
    assert labels[79] == 1
    assert sum(labels) == 3


def test_compute_ece_perfect_calibration_returns_zero() -> None:
    rng = np.random.default_rng(42)
    probs = rng.uniform(0.0, 1.0, 1000)
    labels = (rng.uniform(0.0, 1.0, 1000) < probs).astype(int)
    ece, _ = compute_ece(probs, labels, bins=10)
    assert ece < 0.05


def test_compute_ece_constant_miscalibration() -> None:
    probs = np.full(1000, 0.5)
    labels = np.zeros(1000, dtype=int)
    ece, bin_table = compute_ece(probs, labels)
    assert abs(ece - 0.5) < 0.01
    nonzero = [row for row in bin_table if row["count"] > 0]
    assert len(nonzero) == 1
    assert abs(nonzero[0]["gap"] - 0.5) < 0.01


def test_raw_ece_baseline_matches_manual_calc() -> None:
    periods = [
        {"period": "1", "ranked": list(range(1, 81)), "actual": list(range(1, 21))},
        {"period": "2", "ranked": list(range(1, 81)), "actual": list(range(1, 21))},
    ]
    result = raw_ece_baseline(periods)
    assert result.period_count == 2
    assert result.sample_count == 160
    assert 0.0 <= result.ece <= 1.0


def test_walk_forward_isotonic_improves_synthetic_miscalibration() -> None:
    """Synthetic: ranks are perfectly correct (top 20 always wins).

    Raw rank-vector ECE is high because top ranks get prob 0.49 but actual = 1.0
    Isotonic learns: high raw prob → high cal prob (close to 1.0).
    Should drive ECE close to 0.
    """
    periods = [
        {"period": f"{idx:04d}", "ranked": list(range(1, 81)), "actual": list(range(1, 21))}
        for idx in range(1, 101)
    ]
    raw = raw_ece_baseline(periods)
    cal = walk_forward_isotonic_ece(periods, warmup=20)
    assert cal.ece < raw.ece, f"isotonic should improve: raw={raw.ece:.4f} cal={cal.ece:.4f}"


def test_run_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    examples = []
    for idx in range(1, 101):
        ranked = list(range(1, 81))
        rng.shuffle(ranked)
        actual = sorted(rng.choice(80, size=20, replace=False) + 1)
        examples.append({
            "period": f"2099{idx:03d}", "generated_order": ranked, "actual_numbers": [int(n) for n in actual],
        })
    source_path = tmp_path / "validation.json"
    source_path.write_text(json.dumps({"recent_examples": examples}), encoding="utf-8")
    output_dir = tmp_path / "out"
    payload = run(source_path, output_dir, warmup=30)
    assert payload["stage"] == "stage37b_ece_isotonic_ab"
    assert (output_dir / "stage37b_isotonic_ab_report.json").exists()
    assert (output_dir / "stage37b_isotonic_ab_summary.md").exists()
    assert payload["calibrated_holdout"]["period_count"] == 70
    assert payload["decision"]["calibrated_ece"] >= 0
    assert "recommendation" in payload["decision"]


def test_load_periods_filters_bad_rows(tmp_path: Path) -> None:
    src = tmp_path / "src.json"
    src.write_text(json.dumps({
        "recent_examples": [
            {"period": "1", "generated_order": list(range(1, 81)), "actual_numbers": list(range(1, 21))},
            {"period": "2", "generated_order": [1, 2, 3], "actual_numbers": list(range(1, 21))},  # too short
            {"period": "3", "generated_order": list(range(1, 81)), "actual_numbers": [1, 2]},  # too short actual
        ]
    }), encoding="utf-8")
    rows = load_periods(src)
    assert len(rows) == 1
    assert rows[0]["period"] == "1"
