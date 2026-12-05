"""Tests for Stage59 big-pool optimizer."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.stage59_big_pool_optimizer import run as stage59


def test_zone_take_uses_quota_per_zone() -> None:
    pool = stage59._zone_take(tuple(range(1, 81)), (1, 2, 3, 4))
    assert pool == (1, 21, 22, 41, 42, 43, 61, 62, 63, 64)


def test_exclude_anti_removes_negative_space() -> None:
    row = stage59.Record(
        period="1",
        actual=frozenset(),
        positive=tuple(range(1, 81)),
        anti=tuple(range(1, 81)),
    )
    pool = stage59._exclude_anti(row, count=20, per_zone=1)
    assert len(pool) == 20
    assert {1, 21, 41, 61}.isdisjoint(pool)


def test_run_writes_big_pool_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(2000 + idx), "numbers": list(range(1, 21))}
        for idx in range(1, 7)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(2000 + idx),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for idx in range(1, 7)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "2007",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    config = stage59.Stage59Config(
        history_path=history,
        stage39_report_path=stage39,
        live_forecast_path=live,
        output_dir=tmp_path / "out",
    )
    payload = stage59.run(config)
    assert payload["stage"] == "stage59_big_pool_optimizer"
    assert payload["forward"]["target_period"] == "2007"
    assert (tmp_path / "out" / "stage59_big_pool_report.json").exists()
    assert (tmp_path / "out" / "stage59_big_pool_summary.md").exists()
