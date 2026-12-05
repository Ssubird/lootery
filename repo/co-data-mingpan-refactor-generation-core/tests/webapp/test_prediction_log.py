"""Tests for webapp.services.prediction_log — append-only JSONL + outcome enrichment."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture()
def isolated_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    history = tmp_path / "history.json"
    history.write_text(
        json.dumps([
            {"period": "2026100", "numbers": [1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 21, 22, 23, 24, 25, 31, 32, 33, 34, 35]},
        ]),
        encoding="utf-8",
    )

    import webapp.config as cfg
    monkeypatch.setattr(cfg, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(cfg, "PREDICTIONS_LOG", runtime / "predictions.jsonl")
    monkeypatch.setattr(cfg, "USER_BETS_LOG", runtime / "user_bets.jsonl")
    monkeypatch.setattr(cfg, "MODEL_STATE", runtime / "model_state.json")
    monkeypatch.setattr(cfg, "USER_PREFS", runtime / "user_prefs.json")
    monkeypatch.setattr(cfg, "TASK_QUEUE_DIR", runtime / "task_queue")
    monkeypatch.setattr(cfg, "RUNS_DIR", runtime / "runs")
    monkeypatch.setattr(cfg, "HISTORY_PATH", history)

    import webapp.services.prediction_log as pl
    importlib.reload(pl)
    return pl


def test_append_writes_jsonl(isolated_log) -> None:
    pl = isolated_log
    pl.append({
        "period": "2026128",
        "decision_time": "2026-05-20T08:00:00+00:00",
        "main": {"ticket": [1, 2, 3, 4, 5], "policy": "top3_fill2"},
        "exploration": [],
    })
    import webapp.config as cfg
    rows = cfg.PREDICTIONS_LOG.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    parsed = json.loads(rows[0])
    assert parsed["period"] == "2026128"
    assert parsed["actual_numbers"] is None


def test_update_outcomes_settles_hit5(isolated_log) -> None:
    pl = isolated_log
    pl.append({
        "period": "2026100",
        "main": {"ticket": [1, 2, 3, 4, 5], "policy": "top3_fill2"},
        "exploration": [{"ticket": [11, 12, 13, 14, 15], "policy": "exp"}],
    })
    n = pl.update_outcomes()
    assert n == 1
    rows = pl.recent(limit=10)
    assert rows[0]["main_hits"] == 5
    assert rows[0]["main_net_profit"] == 50000 - 10.0  # stake 2*5
    assert rows[0]["exploration_hits"] == [5]


def test_update_outcomes_skips_unsettled(isolated_log) -> None:
    pl = isolated_log
    pl.append({
        "period": "2026999",
        "main": {"ticket": [1, 2, 3, 4, 5]},
    })
    assert pl.update_outcomes() == 0


def test_recent_limits_and_sorts(isolated_log) -> None:
    pl = isolated_log
    for period in ["2026100", "2026101", "2026102"]:
        pl.append({"period": period, "main": {"ticket": [1, 2, 3, 4, 5]}})
    rows = pl.recent(limit=2)
    assert [r["period"] for r in rows] == ["2026102", "2026101"]


def test_get_by_period(isolated_log) -> None:
    pl = isolated_log
    pl.append({"period": "2026128", "main": {"ticket": [1, 2, 3, 4, 5]}})
    row = pl.get("2026128")
    assert row is not None
    assert row["period"] == "2026128"
    assert pl.get("nonexistent") is None


def test_duplicate_refreshes_render_as_one_period_with_latest_ticket(isolated_log) -> None:
    pl = isolated_log
    pl.append({"period": "2026128", "main": {"ticket": [1, 2, 3, 4, 5]}})
    pl.append({"period": "2026128", "main": {"ticket": [6, 7, 8, 9, 10]}})

    assert [row["period"] for row in pl.recent(limit=10)] == ["2026128"]
    assert pl.list_filtered()[0]["main"]["ticket"] == [6, 7, 8, 9, 10]
    assert pl.get("2026128")["main"]["ticket"] == [6, 7, 8, 9, 10]

    import webapp.config as cfg
    assert len(cfg.PREDICTIONS_LOG.read_text(encoding="utf-8").splitlines()) == 2
