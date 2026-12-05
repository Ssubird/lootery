"""Tests for Stage58 anti-pool experiment."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.stage58_anti_pool import run as stage58


def test_balanced_pool_takes_low_support_from_each_zone() -> None:
    ranking = tuple(range(1, 81))
    pool = stage58._balanced_pool(ranking, per_zone=2)
    assert pool == (1, 2, 21, 22, 41, 42, 61, 62)


def test_support_ranking_reverses_model_support() -> None:
    ranking = stage58._support_ranking((
        {"score": 0.9, "ticket": [1, 2, 3, 4, 5]},
        {"score": 0.8, "ticket": [1, 2, 6, 7, 8]},
    ))
    assert ranking.positive[:2] == (1, 2)
    assert 1 not in ranking.anti[:10]
    assert ranking.zero_score_tickets == 0


def test_run_writes_report_and_forward_pool(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    rows = [
        {"period": "1001", "numbers": list(range(1, 21))},
        {"period": "1002", "numbers": list(range(21, 41))},
    ]
    history.write_text(json.dumps(rows), encoding="utf-8")
    report = tmp_path / "stage39.json"
    report.write_text(json.dumps({
        "decisions": [
            {"period": "1001", "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}]},
            {"period": "1002", "top_k": [{"score": 1.0, "ticket": [21, 22, 23, 24, 25]}]},
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "1003",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 21, 22, 41]}],
    }), encoding="utf-8")
    config = stage58.Stage58Config(
        history_path=history,
        stage39_report_path=report,
        live_forecast_path=live,
        archive_root=tmp_path / "archive",
        output_dir=tmp_path / "out",
    )
    payload = stage58.run(config)
    assert payload["stage"] == "stage58_anti_pool"
    assert payload["forward"]["target_period"] == "1003"
    assert len(payload["forward"]["pools"]["anti_pool1_balanced12"]) == 12
    assert (tmp_path / "out" / "stage58_anti_pool_report.json").exists()
    assert (tmp_path / "out" / "stage58_anti_pool_summary.md").exists()
