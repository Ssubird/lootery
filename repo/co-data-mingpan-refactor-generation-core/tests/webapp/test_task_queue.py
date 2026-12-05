"""Tests for webapp.services.task_queue — file-lock JSON queue (frozen dataclass + replace)."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture()
def isolated_queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    history = tmp_path / "keno8_history.json"
    history.write_text("[]", encoding="utf-8")

    import webapp.config as cfg
    monkeypatch.setattr(cfg, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(cfg, "TASK_QUEUE_DIR", runtime / "task_queue")
    monkeypatch.setattr(cfg, "RUNS_DIR", runtime / "runs")
    monkeypatch.setattr(cfg, "HISTORY_PATH", history)
    monkeypatch.setattr(cfg, "PREDICTIONS_LOG", runtime / "predictions.jsonl")
    monkeypatch.setattr(cfg, "USER_BETS_LOG", runtime / "user_bets.jsonl")
    monkeypatch.setattr(cfg, "MODEL_STATE", runtime / "model_state.json")
    monkeypatch.setattr(cfg, "USER_PREFS", runtime / "user_prefs.json")

    import webapp.services.task_queue as task_queue
    importlib.reload(task_queue)
    return task_queue


def test_enqueue_creates_pending_file(isolated_queue) -> None:
    tq = isolated_queue
    task = tq.enqueue("data_update")
    assert task.kind == "data_update"
    assert task.state == "pending"
    import webapp.config as cfg
    pending = list((cfg.TASK_QUEUE_DIR / "pending").glob("*.json"))
    assert len(pending) == 1


def test_enqueue_unknown_kind_raises(isolated_queue) -> None:
    tq = isolated_queue
    with pytest.raises(ValueError, match="unknown task kind"):
        tq.enqueue("nope")


def test_enqueue_predict_sets_output_dir(isolated_queue) -> None:
    tq = isolated_queue
    task = tq.enqueue("predict")
    assert task.output_dir is not None
    assert task.task_id in task.output_dir


def test_enqueue_retrain_verifier_sets_output_dir(isolated_queue) -> None:
    tq = isolated_queue
    task = tq.enqueue("retrain_verifier")
    assert task.output_dir is not None
    assert task.task_id in task.output_dir


def test_predict_command_invokes_live_gbm_forecast(isolated_queue) -> None:
    tq = isolated_queue
    task = tq.enqueue("predict")
    cmd = tq._build_command(task)
    assert "scripts/run_live_gbm_forecast.py" in cmd
    assert "--output-dir" in cmd
    assert task.output_dir is not None
    assert task.output_dir in cmd


def test_superseded_native_predict_kind_is_rejected(isolated_queue) -> None:
    with pytest.raises(ValueError, match="unknown task kind"):
        isolated_queue.enqueue("predict_native")


def test_retrain_backbone_kind_removed(isolated_queue) -> None:
    """The obsolete core-retrain task name must remain rejected."""
    with pytest.raises(ValueError, match="unknown task kind"):
        isolated_queue.enqueue("retrain_backbone")


def test_derivative_refresh_invokes_refit_chain(isolated_queue) -> None:
    tq = isolated_queue
    task = tq.enqueue("derivative_refresh")
    cmd = tq._build_command(task)
    assert "scripts/run_derivative_refresh.py" in cmd
    assert "--output-dir" in cmd
    assert task.output_dir is not None
    assert task.output_dir in cmd


def test_data_update_command_refreshes_full_daily_pipeline(isolated_queue) -> None:
    tq = isolated_queue
    task = tq.enqueue("data_update")
    cmd = tq._build_command(task)
    assert cmd == [sys.executable, "scripts/run_data_update.py"]


def test_list_tasks_finds_pending(isolated_queue) -> None:
    tq = isolated_queue
    t1 = tq.enqueue("data_update")
    t2 = tq.enqueue("predict")
    rows = tq.list_tasks()
    ids = {r.task_id for r in rows}
    assert t1.task_id in ids
    assert t2.task_id in ids


def test_get_task_by_id(isolated_queue) -> None:
    tq = isolated_queue
    t = tq.enqueue("data_update")
    found = tq.get_task(t.task_id)
    assert found is not None
    assert found.task_id == t.task_id


def test_post_processing_failure_is_persisted_as_failed_done_task(isolated_queue) -> None:
    tq = isolated_queue
    task = tq.enqueue("predict")
    tq._write(task, "done")
    failed = tq.mark_post_processing_failed(task, RuntimeError("marker mismatch"))

    assert failed.state == "failed"
    assert failed.finished_at is not None
    assert failed.error == "post_processing: RuntimeError: marker mismatch"
    persisted = tq.get_task(task.task_id)
    assert persisted is not None
    assert persisted.state == "failed"
    assert persisted.finished_at == failed.finished_at
    assert persisted.error == failed.error


def test_dataclass_is_frozen_uses_replace(isolated_queue) -> None:
    """pro §2 fix: Task is @dataclass(frozen=True), must use dataclasses.replace."""
    from dataclasses import FrozenInstanceError, replace
    tq = isolated_queue
    t = tq.enqueue("data_update")
    with pytest.raises(FrozenInstanceError):
        t.state = "running"  # type: ignore[misc]
    t2 = replace(t, state="running")
    assert t2.state == "running"
    assert t.state == "pending"  # original unchanged


# ---- ① A: enqueue de-dup (连点两次不再堆重复) ----

def test_dedupe_rejects_second_pending_of_same_kind(isolated_queue) -> None:
    tq = isolated_queue
    first = tq.enqueue("full_refresh", dedupe=True)
    with pytest.raises(tq.DuplicateTaskError) as exc:
        tq.enqueue("full_refresh", dedupe=True)
    assert exc.value.existing.task_id == first.task_id  # points at the in-flight one


def test_dedupe_off_by_default_allows_duplicates(isolated_queue) -> None:
    """auto-enqueue paths (reconcile after a run) must NOT be de-duped."""
    tq = isolated_queue
    tq.enqueue("reconcile")
    tq.enqueue("reconcile")  # no raise — default dedupe=False
    import webapp.config as cfg
    pending = list((cfg.TASK_QUEUE_DIR / "pending").glob("*.json"))
    assert len(pending) == 2


def test_dedupe_allows_different_kinds(isolated_queue) -> None:
    tq = isolated_queue
    tq.enqueue("full_refresh", dedupe=True)
    tq.enqueue("predict", dedupe=True)  # different kind, no raise


# ---- ① B: cancel pending (取消排队任务) ----

def test_cancel_pending_moves_to_done_cancelled(isolated_queue) -> None:
    tq = isolated_queue
    task = tq.enqueue("full_refresh")
    cancelled = tq.cancel_pending(task.task_id)
    assert cancelled.state == "cancelled"
    import webapp.config as cfg
    assert not list((cfg.TASK_QUEUE_DIR / "pending").glob("*.json"))
    done = tq.get_task(task.task_id)
    assert done is not None and done.state == "cancelled"


def test_cancel_nonpending_raises(isolated_queue) -> None:
    """Only pending tasks can be cancelled — a missing/running one must surface (G8)."""
    tq = isolated_queue
    with pytest.raises(ValueError, match="not pending"):
        tq.cancel_pending("does-not-exist")


# ---- ① C: reap orphaned running on startup (重启不再假装在跑) ----

def test_reap_orphaned_running_marks_interrupted_no_rerun(isolated_queue) -> None:
    from dataclasses import replace
    tq = isolated_queue
    task = tq.enqueue("full_refresh")
    # Simulate a worker that died mid-task: file sits in running/, never finalized.
    import webapp.config as cfg
    src = cfg.TASK_QUEUE_DIR / "pending" / f"{task.task_id}.json"
    running = cfg.TASK_QUEUE_DIR / "running" / f"{task.task_id}.json"
    running.parent.mkdir(parents=True, exist_ok=True)
    src.rename(running)

    reaped = tq.reap_orphaned_running()
    assert len(reaped) == 1
    assert reaped[0].state == "interrupted"
    # not auto-rerun: nothing back in pending, original is in done/ as interrupted
    assert not list((cfg.TASK_QUEUE_DIR / "pending").glob("*.json"))
    assert not list((cfg.TASK_QUEUE_DIR / "running").glob("*.json"))
    final = tq.get_task(task.task_id)
    assert final is not None and final.state == "interrupted"


def test_reap_orphaned_running_noop_when_clean(isolated_queue) -> None:
    tq = isolated_queue
    assert tq.reap_orphaned_running() == []
