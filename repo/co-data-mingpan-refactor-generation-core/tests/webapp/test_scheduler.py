"""Tests for scheduler freshness logic (claude_方案 v7 Phase B)."""
from __future__ import annotations

import importlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


@pytest.fixture()
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    import webapp.config as cfg
    monkeypatch.setattr(cfg, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(cfg, "USER_PREFS", runtime / "user_prefs.json")
    monkeypatch.setattr(cfg, "MODEL_STATE", runtime / "model_state.json")
    monkeypatch.setattr(cfg, "PREDICTIONS_LOG", runtime / "predictions.jsonl")
    monkeypatch.setattr(cfg, "USER_BETS_LOG", runtime / "user_bets.jsonl")
    monkeypatch.setattr(cfg, "TASK_QUEUE_DIR", runtime / "task_queue")
    monkeypatch.setattr(cfg, "RUNS_DIR", runtime / "runs")

    import webapp.services.model_state as ms
    import webapp.services.scheduler as sch
    importlib.reload(ms)
    importlib.reload(sch)
    return sch, ms


def test_freshness_all_stale_when_never_run(isolated) -> None:
    sch, _ = isolated
    f = sch.check_freshness()
    assert set(f.keys()) == {"T1", "T2", "T3"}
    assert all(v["stale"] for v in f.values())


def test_freshness_recent_run_not_stale(isolated, monkeypatch) -> None:
    sch, ms = isolated
    ms.record("T1", status="success", artifact_id="x", note="just ran")
    f = sch.check_freshness()
    assert f["T1"]["stale"] is False
    assert f["T2"]["stale"] is True  # not recorded


def test_freshness_old_run_is_stale(isolated, monkeypatch) -> None:
    sch, ms = isolated
    # Manually set an ancient timestamp
    state = ms.load()
    old = (datetime.now(timezone.utc) - timedelta(days=400)).isoformat(timespec="seconds")
    state["tiers"]["T2"]["last_run_at"] = old
    state["tiers"]["T2"]["last_status"] = "success"
    state["updated_at"] = old
    from webapp.config import MODEL_STATE
    MODEL_STATE.write_text(json.dumps(state), encoding="utf-8")
    f = sch.check_freshness()
    assert f["T2"]["stale"] is True
    assert f["T2"]["stale_for_sec"] > 0


def test_save_load_prefs(isolated) -> None:
    sch, _ = isolated
    sch.save_prefs({"auto_predict_on_visit": True, "preferred_risk_mode": "aggressive"})
    loaded = sch.load_prefs()
    assert loaded["auto_predict_on_visit"] is True
    assert loaded["preferred_risk_mode"] == "aggressive"


def test_should_trigger_respects_interval(isolated) -> None:
    sch, _ = isolated
    assert sch.should_trigger("data_update") is True
    sch.mark_triggered("data_update")
    assert sch.should_trigger("data_update", min_interval_sec=3600) is False


# -- visit 自动追平已撤销 (2026-05-31) -------------------------------------------
# auto_enqueue_on_visit 已删除：打开页面不再自动入队任何刷新任务（根因是 running 的
# data_update 无法取消，表现为『一启动就自动刷新、卡着、取消不了』）。数据刷新统一走
# 『一键全更新』按钮。两个 pref 默认都关；仅保留 prefs/freshness 机制供新鲜度查询。

def test_prefs_default_both_auto_off(isolated) -> None:
    sch, _ = isolated
    p = sch.load_prefs()
    assert p["auto_update_on_visit"] is False
    assert p["auto_predict_on_visit"] is False


def test_auto_enqueue_on_visit_removed(isolated) -> None:
    """The visit auto-enqueue entry point is gone —打开页面不再自动入队。"""
    sch, _ = isolated
    assert not hasattr(sch, "auto_enqueue_on_visit")
