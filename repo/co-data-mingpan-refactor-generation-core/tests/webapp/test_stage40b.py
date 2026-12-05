"""Tests for Stage40b motif lookahead audit (claude_方案 v7 Phase E)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments" / "stage40b_motif_lookahead_audit"

spec = importlib.util.spec_from_file_location("stage40b_run", EXPERIMENT / "run.py")
stage40b = importlib.util.module_from_spec(spec)
sys.modules["stage40b_run"] = stage40b
spec.loader.exec_module(stage40b)


def _write_pattern(path: Path, hubs: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            "top10_hubs": [{"number": h, "hot_pair_count": 50} for h in hubs],
            "expected_pair_rate": 0.06,
            "period_count": 100,
        }),
        encoding="utf-8",
    )


def _write_history(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows), encoding="utf-8")


def test_top_pairs_from_hubs_built_from_hub_combinations(tmp_path: Path) -> None:
    pattern_path = tmp_path / "p.json"
    _write_pattern(pattern_path, [1, 2, 3, 4])
    report = stage40b._load_pattern_report(pattern_path)
    pairs = stage40b._top_pairs_from_hubs(report)
    # C(4,2) = 6 pairs
    assert len(pairs) == 6
    assert (1, 2) in pairs
    assert (3, 4) in pairs


def test_pair_in_draw() -> None:
    assert stage40b._pair_in_draw((1, 2), {1, 2, 3}) is True
    assert stage40b._pair_in_draw((1, 4), {1, 2, 3}) is False


def test_binomial_p_value_extremes() -> None:
    # If observed = expected, p ≈ 0.5
    p_mid = stage40b._binomial_one_sided_p(50, 100, 0.5)
    assert 0.3 < p_mid < 0.7
    # If observed >> expected, p → 0
    p_low = stage40b._binomial_one_sided_p(95, 100, 0.5)
    assert p_low < 0.01


def test_audit_window_lift_at_baseline(tmp_path: Path) -> None:
    """If observed rate ≈ expected, lift ≈ 1.0."""
    history = [(str(p), {1, 2, 3, 4, 5}) for p in range(100)]  # tiny world
    pairs = [(1, 2)]  # always present
    result = stage40b._audit_window(pairs, history, 50, expected_rate=1.0)
    assert result["lift"] == pytest.approx(1.0)


def test_run_rejects_when_lift_below_threshold(tmp_path: Path) -> None:
    """Synthesize history where hot pairs almost never co-occur → lift ≈ 0."""
    history_path = tmp_path / "h.json"
    # 30 periods where the "hot" pair {1,2} never both appear
    rows = []
    for i in range(30):
        # Use only number 1, no 2
        rows.append({"period": str(2000 + i), "numbers": [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]})
    _write_history(history_path, rows)

    pattern_path = tmp_path / "p.json"
    _write_pattern(pattern_path, [1, 2])

    cfg = stage40b.Stage40bConfig(
        history_path=history_path,
        pattern_report_path=pattern_path,
        output_dir=tmp_path / "out",
        lookahead_window=20,
    )
    payload = stage40b.run(cfg)
    assert payload["verdict"]["status"] == "rejected"
    assert payload["verdict"]["training_injection_allowed"] is False
    assert payload["primary"]["lift"] < stage40b.REJECT_LIFT_THRESHOLD


def test_run_writes_artifacts(tmp_path: Path) -> None:
    history_path = tmp_path / "h.json"
    _write_history(history_path, [{"period": str(2000 + i), "numbers": list(range(1, 21))} for i in range(300)])
    pattern_path = tmp_path / "p.json"
    _write_pattern(pattern_path, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    cfg = stage40b.Stage40bConfig(
        history_path=history_path,
        pattern_report_path=pattern_path,
        output_dir=tmp_path / "out",
    )
    stage40b.run(cfg)
    assert (tmp_path / "out" / "stage40b_motif_lookahead_report.json").exists()
    assert (tmp_path / "out" / "stage40b_motif_lookahead_summary.md").exists()
