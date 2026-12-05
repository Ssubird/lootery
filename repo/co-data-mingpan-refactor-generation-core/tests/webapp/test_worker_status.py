"""Tests for webapp.services.worker_status.build_status (改造计划 A2).

Guards the worker status-strip view-model. The strip answers three things at a
glance — is the background worker alive, what is it running, how far along — and
the honest red line G8 forbids fabricating a percentage: a running task with no
``progress.json`` must report "运行中" with elapsed only, never a guessed bar.
"""
from __future__ import annotations

import importlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


@pytest.fixture()
def isolated_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()

    import webapp.config as cfg
    monkeypatch.setattr(cfg, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(cfg, "TASK_QUEUE_DIR", runtime / "task_queue")
    monkeypatch.setattr(cfg, "RUNS_DIR", runtime / "runs")
    monkeypatch.setattr(cfg, "WORKER_HEARTBEAT", runtime / "worker_heartbeat.json")
    monkeypatch.setattr(cfg, "PREDICTIONS_LOG", runtime / "predictions.jsonl")
    monkeypatch.setattr(cfg, "USER_BETS_LOG", runtime / "user_bets.jsonl")

    import webapp.services.task_queue as task_queue
    importlib.reload(task_queue)  # rebind module-level TASK_QUEUE_DIR/RUNS_DIR to tmp
    from webapp.services import worker_status
    return worker_status, task_queue, cfg


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _write_heartbeat(cfg, *, age_seconds: float) -> None:
    beat_at = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
    cfg.WORKER_HEARTBEAT.parent.mkdir(parents=True, exist_ok=True)
    cfg.WORKER_HEARTBEAT.write_text(
        json.dumps({"beat_at": _iso(beat_at), "pid": 123, "current_task_id": None}),
        encoding="utf-8",
    )


def _write_running_task(task_queue, output_dir: Path, *, kind: str = "full_refresh") -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc) - timedelta(seconds=5)
    task = task_queue.Task(
        task_id="2026-01-01T00-00-00+00-00__" + kind + "__cafef00d",
        kind=kind,
        args={},
        created_at="2026-01-01T00:00:00+00:00",
        state="running",
        started_at=_iso(started),
        output_dir=str(output_dir),
    )
    task_queue._write(task, "running")


def _write_progress(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "progress.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def test_offline_when_no_heartbeat_no_running(isolated_status) -> None:
    worker_status, _, _ = isolated_status
    status = worker_status.build_status()
    assert status["state"] == "offline"
    assert status["online"] is False
    assert status["running"] is None
    assert status["pct"] is None
    assert status["show_bar"] is False
    assert status["pending_count"] == 0


def test_stale_heartbeat_reads_offline(isolated_status) -> None:
    worker_status, _, cfg = isolated_status
    _write_heartbeat(cfg, age_seconds=worker_status.ONLINE_GRACE_SEC + 30)
    status = worker_status.build_status()
    assert status["state"] == "offline"
    assert status["online"] is False
    assert status["heartbeat_age_seconds"] is not None


def test_fresh_heartbeat_reads_idle(isolated_status) -> None:
    worker_status, _, cfg = isolated_status
    _write_heartbeat(cfg, age_seconds=1)
    status = worker_status.build_status()
    assert status["state"] == "idle"
    assert status["online"] is True
    assert status["running"] is None
    assert status["show_bar"] is False


def test_idle_reports_pending_count(isolated_status) -> None:
    worker_status, task_queue, cfg = isolated_status
    _write_heartbeat(cfg, age_seconds=1)
    task_queue.enqueue("data_update")
    task_queue.enqueue("predict")
    status = worker_status.build_status()
    assert status["state"] == "idle"
    assert status["pending_count"] == 2
    assert "2" in status["detail"]


def test_running_task_is_alive_even_with_stale_heartbeat(isolated_status, tmp_path) -> None:
    """A long task blocks the heartbeat loop; the running/ file is proof-of-life (G8)."""
    worker_status, task_queue, cfg = isolated_status
    _write_heartbeat(cfg, age_seconds=worker_status.ONLINE_GRACE_SEC + 60)
    _write_running_task(task_queue, tmp_path / "runs" / "r1")
    status = worker_status.build_status()
    assert status["online"] is True
    assert status["state"] == "busy"
    assert status["running"]["kind"] == "full_refresh"


def test_busy_without_progress_never_fabricates_pct(isolated_status, tmp_path) -> None:
    worker_status, task_queue, _ = isolated_status
    _write_running_task(task_queue, tmp_path / "runs" / "r2")
    status = worker_status.build_status()
    assert status["state"] == "busy"
    assert status["pct"] is None
    assert status["show_bar"] is False
    assert "已运行" in status["detail"]
    assert "步" not in status["detail"]  # no fabricated step count


def test_busy_with_progress_reports_step_and_pct(isolated_status, tmp_path) -> None:
    worker_status, task_queue, _ = isolated_status
    out = tmp_path / "runs" / "r3"
    _write_running_task(task_queue, out)
    _write_progress(out, {"step": 2, "total": 5, "label": "Stage52 predict", "phase": "running"})
    status = worker_status.build_status()
    assert status["state"] == "busy"
    assert status["pct"] == 40
    assert status["show_bar"] is True
    assert "第 2/5 步" in status["detail"]
    assert "Stage52 predict" in status["detail"]


def test_progress_pct_clamps_when_step_exceeds_total(isolated_status, tmp_path) -> None:
    worker_status, task_queue, _ = isolated_status
    out = tmp_path / "runs" / "r4"
    _write_running_task(task_queue, out)
    _write_progress(out, {"step": 9, "total": 5, "label": "overflow"})
    status = worker_status.build_status()
    assert status["pct"] == 100  # min(step, total) — never reports >100


def test_partial_progress_missing_total_does_not_fabricate(isolated_status, tmp_path) -> None:
    """Garbage/partial progress.json (step but no total) must not invent a bar (G8)."""
    worker_status, task_queue, _ = isolated_status
    out = tmp_path / "runs" / "r5"
    _write_running_task(task_queue, out)
    _write_progress(out, {"step": 3, "label": "no total here"})
    status = worker_status.build_status()
    assert status["pct"] is None
    assert status["show_bar"] is False
    assert "步" not in status["detail"]
