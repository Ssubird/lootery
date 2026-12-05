"""Independent worker process for the task queue (claude_方案 v7 §3.2, pro §2).

Run separately from the webapp server:
    python -m webapp.worker

The webapp server only enqueues tasks (set ``WEBAPP_RUN_WORKER=1`` for the
in-process dev mode, off by default to avoid uvicorn --reload double-spawn).

The worker:
  1. Polls ``data/runtime/task_queue/pending`` every ``POLL_INTERVAL_SEC``
  2. Picks the oldest task, executes it (via subprocess), persists final state
  3. After a successful live forecast, publishes its immutable generation to
     the stable production directory, then appends the decision to history
  4. After ``retrain_*`` tasks finish, registers the produced artifact as a
     shadow candidate (never auto-promotes)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from co_data_mingpan import registry
from co_data_mingpan.artifact_generation import (
    json_generation_id,
    publish_generation,
    validate_published_generation,
)
from co_data_mingpan.experiments_catalog import catalog

from webapp import config
from webapp.config import RUNS_DIR, ensure_runtime_dirs
from webapp.services import model_state, prediction_log, report_paths, task_queue

POLL_INTERVAL_SEC = 5
log = logging.getLogger("webapp.worker")

# Stable production output dirs — single source in report_paths (改造计划 A5).
LIVE_FORECAST_PRODUCTION_DIR = report_paths.LIVE_FORECAST_DIR
FORECAST_GENERATION_FILES = ("daily_forecast.json", "live_forecast.json")

_stop = False


def _on_signal(signum, frame):  # noqa: ARG001
    global _stop
    log.info("Worker received signal %s, will exit after current task", signum)
    _stop = True


def _post_predict(task: task_queue.Task) -> None:
    """Publish a successful live forecast before recording its decision."""
    if task.kind != "predict" or task.state != "success":
        return
    if not task.output_dir:
        raise ValueError(f"predict task {task.task_id}: output_dir is required")
    run_dir = Path(task.output_dir)
    decision_path = run_dir / "daily_forecast.json"
    if not decision_path.is_file():
        raise FileNotFoundError(
            f"predict task {task.task_id}: daily forecast missing: {decision_path}"
        )
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    filenames = ("daily_forecast.json", "live_forecast.json")
    sources = {filename: run_dir / filename for filename in filenames}
    generation_id = json_generation_id(sources)
    publish_generation(
        sources,
        LIVE_FORECAST_PRODUCTION_DIR,
        generation_id=generation_id,
    )
    validate_published_generation(LIVE_FORECAST_PRODUCTION_DIR, filenames)
    decision["__run_id"] = task.task_id
    decision["__artifact_id"] = f"runtime/runs/{task.task_id}"
    prediction_log.append(decision)
    updated = prediction_log.update_outcomes()
    log.info(
        "predict task %s: published generation %s and logged decision; outcomes updated for %d rows",
        task.task_id,
        generation_id,
        updated,
    )


def _post_mainline_derivative_refresh(task: task_queue.Task) -> None:
    """After the combined derivative+live GBM task, record both clocks and append
    the freshly-regenerated live GBM forecast to prediction history."""
    if task.kind != "refresh_mainline_derivatives" or task.state != "success":
        return
    decision = _load_published_daily_forecast(task)
    for tier in ("T1", "T3"):
        model_state.record(
            tier=tier,
            status=task.state,
            artifact_id=task.output_dir,
            note=f"task={task.task_id} kind=refresh_mainline_derivatives",
        )
    decision["__run_id"] = task.task_id
    decision["__artifact_id"] = f"runtime/runs/{task.task_id}/refresh_mainline_derivatives"
    prediction_log.append(decision)
    updated = prediction_log.update_outcomes()
    log.info("mainline derivative task %s: logged decision, %d outcomes updated", task.task_id, updated)


# Registry-channel + tier maps derived from the experiments catalog (改造计划 B5) —
# a new experiment declares its tier/channel/expect there, not in dicts here.
_TIER_BY_KIND = {s.kind: s.tier for s in catalog.CATALOG if s.tier}
_RETRAIN_CHANNELS = {
    s.kind: (s.channel, s.expect) for s in catalog.CATALOG if s.register == "retrain"
}


def _post_retrain(task: task_queue.Task) -> None:
    """Register a freshly-trained artifact as shadow candidate (never auto-promote).

    Pro §9: any new model must go through shadow → paper_trade → manual_promote.
    """
    if task.kind not in _RETRAIN_CHANNELS:
        return
    if task.state != "success" or not task.output_dir:
        return
    channel, expected_filename = _RETRAIN_CHANNELS[task.kind]
    report_path = Path(task.output_dir) / expected_filename
    if not report_path.exists():
        raise FileNotFoundError(
            f"retrain task {task.task_id}: expected report missing: {report_path}"
        )
    artifact_id = f"runtime/runs/{task.task_id}"
    metrics: dict = {}
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            for key in ("verdict", "block5_wilson_lb", "hit4_plus_last120", "roi_no5"):
                if key in payload:
                    metrics[key] = payload[key]
    except json.JSONDecodeError as exc:
        raise ValueError(f"retrain task {task.task_id}: invalid report JSON: {report_path}") from exc
    artifact = registry.Artifact(
        artifact_id=artifact_id,
        stage=task.kind,
        channel=channel,
        promotion_status="shadow",
        paths={"report": str(report_path)},
        metrics=metrics,
        note=f"shadow candidate via {task.kind} task {task.task_id}",
    )
    registry.register(artifact, promote=False)
    log.info(
        "retrain task %s: registered %s as shadow candidate on channel %s",
        task.task_id,
        artifact_id,
        channel,
    )


def _post_derivative_refresh(task: task_queue.Task) -> None:
    """Register a successful derivative refit as a SHADOW artifact.

    Consumers resolve the published, content-hashed ``policy_rows`` pointer on the
    next prediction, so the task never mutates a model path in application code.
    """
    if task.kind != "derivative_refresh" or task.state != "success":
        return
    if not task.output_dir:
        raise ValueError(f"derivative_refresh task {task.task_id}: output_dir is required")
    summary_path = Path(task.output_dir) / "derivative_pipeline_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"derivative_refresh task {task.task_id}: summary missing: {summary_path}"
        )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"derivative_refresh task {task.task_id}: malformed summary: {summary_path}"
        ) from exc
    if summary.get("status") != "success":
        raise ValueError(
            f"derivative_refresh task {task.task_id}: summary status={summary.get('status')!r}"
        )
    outputs = summary.get("outputs") or {}
    artifact = registry.Artifact(
        artifact_id=f"runtime/runs/{task.task_id}",
        stage="derivative_refresh",
        channel="derivative_refresh",
        promotion_status="shadow",
        paths={k: v for k, v in outputs.items() if v},
        metrics={"elapsed_seconds": summary.get("elapsed_seconds")},
        note=f"T3 derivative refresh shadow via task {task.task_id}",
    )
    registry.register(artifact, promote=False)
    log.info(
        "derivative_refresh task %s: registered %s as shadow",
        task.task_id,
        artifact.artifact_id,
    )


# Kinds that produce outputs worth a SHADOW lineage entry but lack a richer
# dedicated hook (retrain/derivative refresh register themselves with metrics above).
_RUN_LINEAGE_CHANNELS = {
    s.kind: s.channel for s in catalog.CATALOG if s.register == "lineage"
}
FULL_REFRESH_LIKE_KINDS = {
    "full_refresh",
    "analysis_one_click_refresh",
    "analysis_refresh_with_model",
}


def _post_register_run(task: task_queue.Task) -> None:
    """Record every other successful run with an output_dir as a SHADOW runtime
    artifact (改造计划 A6 / G8) so the registry lineage isn't missing 'the run that
    produced today's outputs'. Never promotes (G3); retrain/derivative refresh tasks
    register themselves with richer metrics in their own hooks."""
    channel = _RUN_LINEAGE_CHANNELS.get(task.kind)
    if channel is None or task.state != "success" or not task.output_dir:
        return
    artifact = registry.Artifact(
        artifact_id=f"runtime/runs/{task.task_id}",
        stage=task.kind,
        channel=channel,
        promotion_status="shadow",
        paths={"output_dir": task.output_dir},
        note=f"runtime {task.kind} shadow lineage via task {task.task_id}",
    )
    registry.register(artifact, promote=False)
    log.info(
        "%s task %s: registered runtime shadow on channel %s",
        task.kind,
        task.task_id,
        channel,
    )


def _post_task(task: task_queue.Task) -> None:
    """Hooks per task kind: update model_state + prediction log + registry."""
    _post_predict(task)
    _post_retrain(task)
    _post_derivative_refresh(task)
    _post_mainline_derivative_refresh(task)
    _post_full_refresh(task)
    _post_register_run(task)
    _post_reconcile_hook(task)
    tier = _TIER_BY_KIND.get(task.kind)
    if tier and task.kind not in FULL_REFRESH_LIKE_KINDS | {"refresh_mainline_derivatives"}:
        model_state.record(
            tier=tier,
            status=task.state,
            artifact_id=task.output_dir,
            note=f"task={task.task_id} kind={task.kind}",
        )


def _post_full_refresh(task: task_queue.Task) -> None:
    """Record only lifecycle tiers that the completed pipeline actually ran."""
    if task.kind not in FULL_REFRESH_LIKE_KINDS or task.state != "success":
        return
    decision = _load_published_daily_forecast(task)
    tiers = ["T1", "T2"]
    if _full_refresh_backbone_ran(task):
        tiers.append("T3")
    for tier in tiers:
        model_state.record(
            tier=tier,
            status=task.state,
            artifact_id=task.output_dir,
            note=f"task={task.task_id} kind={task.kind}",
        )
    decision["__run_id"] = task.task_id
    decision["__artifact_id"] = f"runtime/runs/{task.task_id}/{task.kind}"
    prediction_log.append(decision)
    updated = prediction_log.update_outcomes()
    log.info("full_refresh task %s: logged decision, %d outcomes updated", task.task_id, updated)


def _full_refresh_backbone_ran(task: task_queue.Task) -> bool:
    if not task.output_dir:
        raise ValueError(f"{task.kind} task {task.task_id}: output_dir is required")
    output_dir = Path(task.output_dir)
    summary_path = (
        output_dir / "pipeline_summary.json"
        if task.kind == "full_refresh"
        else output_dir / "_full_refresh" / "pipeline_summary.json"
    )
    if not summary_path.is_file():
        raise FileNotFoundError(f"{task.kind} task {task.task_id}: pipeline summary missing: {summary_path}")
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if payload.get("status") != "success":
        raise ValueError(f"{task.kind} task {task.task_id}: pipeline summary is not successful")
    results = payload.get("results")
    if not isinstance(results, list):
        raise TypeError(f"{task.kind} task {task.task_id}: pipeline results must be a list")
    row = next((item for item in results if item.get("step") == "derivative_refresh"), None)
    if row is None:
        raise ValueError(f"{task.kind} task {task.task_id}: derivative refresh result missing")
    return not bool(row.get("skipped"))


def _post_reconcile_hook(task: task_queue.Task) -> None:
    """Auto-trigger reconciliation after data_update / full_refresh / predict.

    对账任务是 ``--backfill`` 自愈模式: 补齐所有已归档+已开奖但未对账的期。
    所以触发判据不再要求上游 task 整体 success —— full_refresh 即使在 data_update
    之后的训练/预测步失败 (曾因 legacy_three_line_refresh abort 整链), 只要开奖数据已
    更新, 对账仍应补上。backfill 在无缺口时空转返回, failed 触发也无害。
    """
    backfill_kinds = {
        "data_update",
        "full_refresh",
        "analysis_one_click_refresh",
        "analysis_refresh_with_model",
    }
    success_only_kinds = {"predict", "refresh_mainline_derivatives"}
    if task.kind == "reconcile":  # avoid recursion (defense-in-depth)
        return
    if task.kind in success_only_kinds and task.state != "success":
        return
    if task.kind not in backfill_kinds and task.kind not in success_only_kinds:
        return
    task_queue.enqueue("reconcile")
    log.info("auto-enqueued reconcile after %s task %s (state=%s)", task.kind, task.task_id, task.state)


def _load_published_daily_forecast(task: task_queue.Task) -> dict:
    validate_published_generation(LIVE_FORECAST_PRODUCTION_DIR, FORECAST_GENERATION_FILES)
    path = LIVE_FORECAST_PRODUCTION_DIR / "daily_forecast.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"task {task.task_id}: daily forecast must be a JSON object: {path}")
    return data


def _write_heartbeat(current_task_id: str | None = None) -> None:
    """Liveness beat for the status strip (改造计划 A2).

    Written each idle poll and again right after a task finishes. A long-running
    task blocks this loop (subprocess.run), so the heartbeat goes stale mid-task —
    that is why ``worker_status`` also treats a task in the ``running/`` state as
    proof-of-life. ``ensure_runtime_dirs`` already created RUNTIME_DIR, so this
    write is expected to succeed; a failure surfaces loudly rather than silently.
    """
    payload = {
        "beat_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "current_task_id": current_task_id,
    }
    config.WORKER_HEARTBEAT.write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def loop_once() -> task_queue.Task | None:
    ensure_runtime_dirs()
    _write_heartbeat()
    task = task_queue.run_one_pending()
    if task is not None:
        try:
            _post_task(task)
        except Exception as exc:
            task = task_queue.mark_post_processing_failed(task, exc)
            log.exception(
                "task %s post-processing failed; task state changed to failed",
                task.task_id,
            )
        _write_heartbeat()
    return task


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="webapp task worker (independent process)")
    parser.add_argument("--once", action="store_true", help="run a single pending task then exit")
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=POLL_INTERVAL_SEC,
        help="seconds between empty-queue polls (default %(default)s)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    log.info("Worker started. runs_dir=%s", RUNS_DIR)
    # Reap any task left in running/ by a previous (crashed/killed) worker. Its
    # subprocess died with that process; mark interrupted, never auto-rerun (改造计划
    # ① C / G3·G8). Also clears the stale running/ file that made restarts look busy.
    reaped = task_queue.reap_orphaned_running()
    if reaped:
        log.warning("startup: reaped %d orphaned running task(s)", len(reaped))
    if args.once:
        loop_once()
        return 0

    while not _stop:
        task = loop_once()
        if task is None:
            time.sleep(args.poll_interval)
    log.info("Worker exiting cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
