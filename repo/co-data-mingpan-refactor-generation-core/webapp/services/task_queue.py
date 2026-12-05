"""File-lock JSON task queue (claude_方案 v7 §3, pro §2).

Single-process design: one independent worker (`python -m webapp.worker`) consumes
pending tasks. The webapp server only enqueues — does NOT spawn worker threads
(avoids uvicorn --reload double-spawn).

Schema:
  data/runtime/task_queue/<state>/<task_id>.json
  state in {pending, running, done}
  task_id = "<UTC iso>__<kind>__<uuid8>"
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from co_data_mingpan.experiments_catalog import catalog, runner

from webapp.config import RUNS_DIR, TASK_QUEUE_DIR, ROOT, ensure_runtime_dirs

log = logging.getLogger("webapp.task_queue")

# Task kinds + their commands / tiers / output-dir needs are declared once in the
# experiments catalog (改造计划 B5). Adding a kind = add a spec there, not here.
TASK_KINDS = catalog.kinds()
DEFAULT_TIMEOUT_SEC = 1800
PENDING_SCAN_LIMIT = 200  # cap for de-dup / cancel scans over the pending+running dirs


@dataclass(frozen=True)
class Task:
    task_id: str
    kind: str
    args: Mapping[str, Any]
    created_at: str
    state: str = "pending"  # pending|running|success|failed|timeout|cancelled|interrupted
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    log_tail: str | None = None
    error: str | None = None
    output_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "args": dict(self.args),
            "created_at": self.created_at,
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "log_tail": self.log_tail,
            "error": self.error,
            "output_dir": self.output_dir,
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _state_dir(state: str) -> Path:
    return TASK_QUEUE_DIR / state


def _write(task: Task, state: str) -> Path:
    ensure_runtime_dirs()
    path = _state_dir(state) / f"{task.task_id}.json"
    path.write_text(
        json.dumps(task.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def _read(path: Path) -> Task:
    data = json.loads(path.read_text(encoding="utf-8"))
    return Task(
        task_id=data["task_id"],
        kind=data["kind"],
        args=dict(data.get("args") or {}),
        created_at=data["created_at"],
        state=data.get("state", "pending"),
        started_at=data.get("started_at"),
        finished_at=data.get("finished_at"),
        exit_code=data.get("exit_code"),
        log_tail=data.get("log_tail"),
        error=data.get("error"),
        output_dir=data.get("output_dir"),
    )


class DuplicateTaskError(Exception):
    """Raised when an identical-kind task is already pending or running.

    Carries the existing task so the caller (route) can point the user at it
    instead of silently queueing a second copy (改造计划 ① 去重 / G8 显式暴露).
    """

    def __init__(self, existing: Task) -> None:
        self.existing = existing
        super().__init__(
            f"a {existing.kind!r} task is already {existing.state} ({existing.task_id})"
        )


def active_task_of_kind(kind: str) -> Task | None:
    """Return the pending-or-running task of ``kind`` if one exists, else None.

    Used for enqueue de-dup: a single-worker queue runs one task at a time, so a
    second click on the same one-click action should reuse the in-flight task
    rather than pile up a duplicate that the user then cannot cancel.
    """
    for state in ("running", "pending"):
        for task in list_tasks(state=state, limit=PENDING_SCAN_LIMIT):
            if task.kind == kind:
                return task
    return None


def enqueue(
    kind: str, args: Mapping[str, Any] | None = None, *, dedupe: bool = False
) -> Task:
    spec = catalog.spec_for(kind)
    if spec is None:
        raise ValueError(f"unknown task kind: {kind!r} (valid: {sorted(TASK_KINDS)})")
    ensure_runtime_dirs()
    if dedupe:
        existing = active_task_of_kind(kind)
        if existing is not None:
            raise DuplicateTaskError(existing)
    task_id = f"{_utc_now_iso().replace(':', '-')}__{kind}__{uuid.uuid4().hex[:8]}"
    # Runtime jobs write to data/runtime/runs/<task_id>/ — never production outputs.
    output_dir = str(RUNS_DIR / task_id) if spec.writes_runs_dir else None
    task = Task(
        task_id=task_id,
        kind=kind,
        args=dict(args or {}),
        created_at=_utc_now_iso(),
        state="pending",
        output_dir=output_dir,
    )
    _write(task, "pending")
    return task


def list_tasks(state: str | None = None, limit: int = 50) -> list[Task]:
    states = [state] if state else ["pending", "running", "done"]
    tasks: list[Task] = []
    for s in states:
        if not _state_dir(s).exists():
            continue
        for path in sorted(_state_dir(s).glob("*.json"), reverse=True):
            tasks.append(_read(path))
            if len(tasks) >= limit:
                return tasks
    return tasks


def get_task(task_id: str) -> Task | None:
    for state in ("running", "done", "pending"):
        candidate = _state_dir(state) / f"{task_id}.json"
        if candidate.exists():
            return _read(candidate)
    return None


def _build_command(task: Task) -> list[str]:
    """Resolve a task to its subprocess command via the declarative catalog (B5).

    Replaces the former 86-line if-elif dispatch — the per-kind command/output-dir
    rules now live in ``experiments_catalog.catalog`` and are interpreted by ``runner``.
    """
    spec = catalog.spec_for(task.kind)
    if spec is None:
        raise ValueError(f"unknown task kind: {task.kind}")
    return runner.build_command(spec, task.output_dir)


def run_one_pending(timeout_sec: int = DEFAULT_TIMEOUT_SEC) -> Task | None:
    """Pick oldest pending task, run it, persist final state. Returns the
    finalized Task or None if nothing was pending."""
    ensure_runtime_dirs()
    pending = sorted(_state_dir("pending").glob("*.json"))
    if not pending:
        return None
    src = pending[0]
    try:
        task = _read(src)
    except FileNotFoundError:
        return None
    running_path = _state_dir("running") / src.name
    try:
        os.rename(src, running_path)
    except FileNotFoundError:
        return None
    task = replace(task, state="running", started_at=_utc_now_iso())
    _write(task, "running")
    log.info("Running task %s (kind=%s)", task.task_id, task.kind)

    try:
        cmd = _build_command(task)
    except Exception as exc:  # noqa: BLE001
        task = replace(
            task,
            state="failed",
            finished_at=_utc_now_iso(),
            error=f"build_command: {exc}",
        )
        _move_to_done(running_path, task)
        return task

    # Ensure predict output_dir exists
    if task.output_dir:
        Path(task.output_dir).mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    log_buf: list[str] = []
    spec = catalog.spec_for(task.kind)
    effective_timeout = spec.timeout_sec if (spec and spec.timeout_sec) else timeout_sec
    try:
        result = subprocess.run(
            cmd,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=effective_timeout,
        )
        log_buf.append(f"$ {' '.join(cmd)}\n")
        if result.stdout:
            log_buf.append("--- stdout ---\n" + result.stdout[-4000:])
        if result.stderr:
            log_buf.append("--- stderr ---\n" + result.stderr[-4000:])
        new_state = "success" if result.returncode == 0 else "failed"
        task = replace(
            task,
            state=new_state,
            finished_at=_utc_now_iso(),
            exit_code=int(result.returncode),
            log_tail="\n".join(log_buf),
        )
    except subprocess.TimeoutExpired as exc:
        task = replace(
            task,
            state="timeout",
            finished_at=_utc_now_iso(),
            error=f"timeout after {effective_timeout}s",
            log_tail="\n".join(log_buf),
        )
    except Exception as exc:  # noqa: BLE001
        task = replace(
            task,
            state="failed",
            finished_at=_utc_now_iso(),
            error=f"unhandled: {exc}",
            log_tail="\n".join(log_buf),
        )
    _move_to_done(running_path, task)
    return task


def _move_to_done(running_path: Path, task: Task) -> None:
    done_path = _state_dir("done") / running_path.name
    try:
        os.rename(running_path, done_path)
    except FileNotFoundError:
        pass
    _write(task, "done")


def mark_post_processing_failed(task: Task, error: Exception) -> Task:
    """Replace a subprocess success with an explicit post-processing failure."""
    failed = replace(
        task,
        state="failed",
        finished_at=_utc_now_iso(),
        error=f"post_processing: {type(error).__name__}: {error}",
    )
    _write(failed, "done")
    return failed


def cancel_pending(task_id: str) -> Task:
    """Cancel a task that is still PENDING (subprocess not yet started — safe).

    Moves it to done/ marked ``cancelled`` so it disappears from the queue and
    leaves an honest audit trail (G8). Cancelling a RUNNING task is intentionally
    NOT supported here — killing a live subprocess needs process-group handling
    (改造计划 ① 选项 D) and is out of scope for this fix.
    """
    pending_path = _state_dir("pending") / f"{task_id}.json"
    if not pending_path.exists():
        existing = get_task(task_id)
        state = existing.state if existing else "missing"
        raise ValueError(
            f"cannot cancel task {task_id}: not pending (state={state}); "
            "only pending tasks can be cancelled"
        )
    task = _read(pending_path)
    cancelled = replace(task, state="cancelled", finished_at=_utc_now_iso())
    _move_to_done(pending_path, cancelled)
    log.info("cancelled pending task %s (kind=%s)", task_id, task.kind)
    return cancelled


def reap_orphaned_running() -> list[Task]:
    """Mark every leftover ``running/`` task as ``interrupted`` and move to done/.

    Called once at worker startup. A task sitting in ``running/`` after the worker
    died was never finalized — its subprocess is gone with the old process. We mark
    it ``interrupted`` (explicit, logged — never silently dropped, G8) and do NOT
    auto-rerun it: full_refresh / backbone chains take 15–75 min and silently
    restarting one would be a surprise side effect (G3/G8). The user re-triggers
    deliberately if they still want it.

    This also fixes the 'restart still shows running' bug: ``worker_status`` reports
    busy whenever a ``running/`` file exists, so a stale one makes a fresh worker
    look perpetually busy until it is reaped.
    """
    ensure_runtime_dirs()
    reaped: list[Task] = []
    for path in sorted(_state_dir("running").glob("*.json")):
        try:
            task = _read(path)
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        interrupted = replace(
            task,
            state="interrupted",
            finished_at=_utc_now_iso(),
            error="worker restarted while this task was running; not auto-rerun",
        )
        _move_to_done(path, interrupted)
        reaped.append(interrupted)
        log.warning(
            "reaped orphaned running task %s (kind=%s) → interrupted (not rerun)",
            task.task_id,
            task.kind,
        )
    return reaped
