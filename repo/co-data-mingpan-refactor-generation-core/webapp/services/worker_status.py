"""Worker status strip view-model (改造计划 A2).

Answers, at a glance: is the background worker alive, what is it running right now,
and how far along (第 N/total 步). Source-of-truth, no fabrication:

  online   ⟺  heartbeat written within ``ONLINE_GRACE_SEC`` (worker writes one each
              idle poll)  OR  a task is currently in the ``running/`` state — a long
              task blocks the heartbeat loop, but the running file proves the worker
              picked it up.
  progress ⟵  ``<output_dir>/progress.json`` written BY the running script itself
              (step N/total + label). Absent ⟹ report "运行中" with elapsed only,
              never a guessed percentage (诚实红线 G8：不伪造进度).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from webapp import config
from webapp.services import task_queue

ONLINE_GRACE_SEC = 20  # 4× the worker's 5s idle poll — tolerates one missed beat
PENDING_SCAN_LIMIT = 200
PROGRESS_FILENAME = "progress.json"

KIND_LABELS = {
    "data_update": "数据更新",
    "predict": "今日推荐预测",
    "retrain_verifier": "ticket verifier 重训",
    "derivative_refresh": "T3 派生产物重拟合",
    "refresh_mainline_derivatives": "更新派生产物并刷新主线",
    "init_registry": "初始化 registry",
    "full_refresh": "一键全更新",
    "analysis_one_click_refresh": "分析主线一键刷新",
    "analysis_refresh_with_model": "更新方案并重训基模",
    "reconcile": "对账",
    "forward_rule_refresh": "强规则页面一键更新",
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _age_seconds(iso: str | None) -> float | None:
    if not iso:
        return None
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return max(0.0, (_now() - parsed).total_seconds())


def _humanize(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def read_heartbeat() -> dict | None:
    path = config.WORKER_HEARTBEAT
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def read_progress(output_dir: str | None) -> dict | None:
    if not output_dir:
        return None
    path = Path(output_dir) / PROGRESS_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _progress_pct(step: object, total: object) -> int | None:
    if isinstance(step, int) and isinstance(total, int) and total > 0:
        return round(100 * min(step, total) / total)
    return None


def read_task_progress(output_dir: str | None) -> dict | None:
    """Progress snapshot for ONE task's output_dir — 任务详情页进度条的数据源。

    Reads ``<output_dir>/progress.json`` (written live by the running script) and
    adds a computed ``pct``. Returns None when the file doesn't exist yet (pending, or
    the first moment after a script starts). pct stays None unless step/total are real
    ints — 诚实红线 G8：不伪造百分比。
    """
    progress = read_progress(output_dir)
    if not progress:
        return None
    step, total = progress.get("step"), progress.get("total")
    return {
        "step": step,
        "total": total,
        "label": progress.get("label"),
        "phase": progress.get("phase"),
        "pct": _progress_pct(step, total),
    }


def _running_view(task: task_queue.Task) -> dict:
    elapsed = _age_seconds(task.started_at)
    progress = read_progress(task.output_dir) or {}
    step, total, label = progress.get("step"), progress.get("total"), progress.get("label")
    detail = f"已运行 {_humanize(elapsed)}"
    if isinstance(step, int) and isinstance(total, int):
        detail += f" · 第 {step}/{total} 步"
        if label:
            detail += f"：{label}"
    return {
        "task_id": task.task_id,
        "kind": task.kind,
        "kind_label": KIND_LABELS.get(task.kind, task.kind),
        "elapsed_seconds": elapsed,
        "elapsed_human": _humanize(elapsed),
        "pct": _progress_pct(step, total),
        "detail": detail,
    }


def _running_task() -> task_queue.Task | None:
    running = task_queue.list_tasks(state="running", limit=1)
    return running[0] if running else None


def build_status() -> dict:
    """Display-ready view-model for the status strip + ``/api/worker_status``."""
    heartbeat = read_heartbeat()
    hb_age = _age_seconds(heartbeat.get("beat_at")) if heartbeat else None
    running = _running_task()
    pending_count = len(task_queue.list_tasks(state="pending", limit=PENDING_SCAN_LIMIT))

    heartbeat_fresh = hb_age is not None and hb_age <= ONLINE_GRACE_SEC
    online = heartbeat_fresh or running is not None
    running_view = _running_view(running) if running is not None else None

    if not online:
        state, label = "offline", "worker 未启动"
        detail = "后台 worker 没在运行 — 终端执行 python -m webapp.worker 才会消费任务"
    elif running_view is not None:
        state = "busy"
        label = f"运行中 · {running_view['kind_label']}"
        detail = running_view["detail"]
    else:
        state, label = "idle", "worker 在线 · 空闲"
        detail = f"队列空闲（{pending_count} 个等待）" if pending_count else "队列空闲"

    pct = running_view["pct"] if running_view else None
    return {
        "state": state,
        "online": online,
        "label": label,
        "detail": detail,
        "pct": pct,
        "show_bar": pct is not None,
        "pending_count": pending_count,
        "heartbeat_age_seconds": hb_age,
        "running": running_view,
    }
