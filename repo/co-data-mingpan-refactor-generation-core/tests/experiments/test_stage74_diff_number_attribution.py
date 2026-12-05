"""Tests for Stage74 diff number attribution."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.stage74_diff_number_attribution import run as stage74


def test_diff_row_counts_added_and_removed_hits() -> None:
    row = type("Row", (), {"actual": frozenset({3, 5, 7})})()
    result = stage74._diff_row(row, (1, 2, 3, 4), (3, 4, 5, 6))
    assert result["added_count"] == 2
    assert result["removed_count"] == 2
    assert result["added_hits"] == 1
    assert result["removed_hits"] == 0


def test_forward_pool_diff_sorts_numbers() -> None:
    result = stage74._forward_pool_diff((5, 1, 2), (2, 3, 4))
    assert result["added"] == [3, 4]
    assert result["removed"] == [1, 5]


def test_run_writes_stage74_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9800 + index), "numbers": list(range(1, 21))}
        for index in range(1, 42)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9800 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(10, 42)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9842",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage74.run(stage74.Stage74Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage74_diff_number_attribution"
    assert payload["forward_diff"]["target_period"] == "9842"
    assert (tmp_path / "out" / "stage74_diff_number_attribution_report.json").exists()
