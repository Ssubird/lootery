"""Tests for webapp.worker T3 derivative-refresh post hooks.

A successful ``derivative_refresh`` task must bump the T3 lifecycle clock and
register its outputs as SHADOW artifacts without automatic promotion.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture()
def isolated_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    reg_path = tmp_path / "registry.json"

    import webapp.config as cfg
    monkeypatch.setattr(cfg, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(cfg, "TASK_QUEUE_DIR", runtime / "task_queue")
    monkeypatch.setattr(cfg, "RUNS_DIR", runtime / "runs")
    monkeypatch.setattr(cfg, "MODEL_STATE", runtime / "model_state.json")
    monkeypatch.setattr(cfg, "PREDICTIONS_LOG", runtime / "predictions.jsonl")
    monkeypatch.setattr(cfg, "USER_BETS_LOG", runtime / "user_bets.jsonl")
    monkeypatch.setattr(cfg, "USER_PREFS", runtime / "user_prefs.json")

    from webapp.services import model_state
    monkeypatch.setattr(model_state, "MODEL_STATE", runtime / "model_state.json")

    from co_data_mingpan import registry
    monkeypatch.setattr(registry, "REGISTRY_PATH", reg_path)

    import webapp.worker as worker
    monkeypatch.setattr(worker.task_queue, "TASK_QUEUE_DIR", runtime / "task_queue")
    monkeypatch.setattr(worker.task_queue, "RUNS_DIR", runtime / "runs")
    worker.LIVE_FORECAST_PRODUCTION_DIR = runtime / "live_forecast"
    return worker, model_state, registry


def _make_derivative_task(output_dir: Path, *, summary_status: str = "success"):
    from webapp.services.task_queue import Task

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "derivative_pipeline_summary.json").write_text(
        json.dumps(
            {
                "kind": "derivative_refresh",
                "status": summary_status,
                "elapsed_seconds": 12.3,
                "outputs": {"policy_rows_dir": str(output_dir / "policy_rows")},
            }
        ),
        encoding="utf-8",
    )
    return Task(
        task_id="2026-01-01T00-00-00+00-00__derivative_refresh__deadbeef",
        kind="derivative_refresh",
        args={},
        created_at="2026-01-01T00:00:00+00:00",
        state="success",
        output_dir=str(output_dir),
    )


def test_predict_publication_failure_happens_before_prediction_log(isolated_worker, tmp_path, monkeypatch) -> None:
    worker, model_state, _ = isolated_worker
    task = _make_run_task("predict", tmp_path / "runs" / "predict")
    run_dir = Path(task.output_dir)
    generation_id = "generation-test"
    for filename in ("daily_forecast.json", "live_forecast.json"):
        (run_dir / filename).write_text(
            json.dumps({"generation_id": generation_id, "target_period": "2026135"}),
            encoding="utf-8",
        )

    logged: list[dict] = []
    monkeypatch.setattr(worker.prediction_log, "append", logged.append)

    def fail_publish(*args, **kwargs):
        raise RuntimeError("publication failed")

    monkeypatch.setattr(worker, "publish_generation", fail_publish)
    with pytest.raises(RuntimeError, match="publication failed"):
        worker._post_task(task)
    assert logged == []
    assert model_state.load()["tiers"]["T1"]["last_run_at"] is None


def test_loop_once_persists_publication_failure_as_failed_task(
    isolated_worker,
    tmp_path,
    monkeypatch,
) -> None:
    worker, model_state, _ = isolated_worker
    task = _make_run_task("predict", tmp_path / "runs" / "predict-loop")
    generation_id = "generation-loop"
    for filename in ("daily_forecast.json", "live_forecast.json"):
        (Path(task.output_dir) / filename).write_text(
            json.dumps({"generation_id": generation_id, "target_period": "2026135"}),
            encoding="utf-8",
        )
    monkeypatch.setattr(worker.task_queue, "run_one_pending", lambda: task)
    monkeypatch.setattr(worker, "_write_heartbeat", lambda current_task_id=None: None)
    monkeypatch.setattr(
        worker,
        "publish_generation",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("publication failed")),
    )

    result = worker.loop_once()

    assert result is not None
    assert result.state == "failed"
    assert result.error == "post_processing: RuntimeError: publication failed"
    assert model_state.load()["tiers"]["T1"]["last_run_at"] is None


def test_post_task_records_t3_after_valid_derivative_publication(isolated_worker, tmp_path) -> None:
    """A valid chain updates the T3 clock only after its output is accepted."""
    worker, model_state, _ = isolated_worker
    task = _make_derivative_task(tmp_path / "runs" / "derivative1")
    worker._post_task(task)
    t3 = model_state.load()["tiers"]["T3"]
    assert t3["last_run_at"] is not None
    assert t3["last_status"] == "success"


def test_derivative_refresh_registers_shadow_never_promote(isolated_worker, tmp_path) -> None:
    worker, _, registry = isolated_worker
    task = _make_derivative_task(tmp_path / "runs" / "derivative2")
    worker._post_derivative_refresh(task)
    reg = registry.load()
    arts = [a for a in reg["artifacts"] if a.get("channel") == "derivative_refresh"]
    assert len(arts) == 1
    assert arts[0]["promotion_status"] == "shadow"
    assert arts[0]["artifact_id"] not in reg.get("promoted_by_channel", {}).values()


def test_derivative_refresh_failed_summary_is_explicit_failure(isolated_worker, tmp_path) -> None:
    worker, _, registry = isolated_worker
    task = _make_derivative_task(tmp_path / "runs" / "derivative3", summary_status="failed")
    with pytest.raises(ValueError, match="summary status='failed'"):
        worker._post_derivative_refresh(task)
    assert not [a for a in registry.load()["artifacts"] if a.get("channel") == "derivative_refresh"]


def test_full_refresh_success_records_t3(isolated_worker, tmp_path) -> None:
    """A full refresh that refits derivatives must also refresh T3."""
    worker, model_state, _ = isolated_worker
    _write_published_forecast(worker.LIVE_FORECAST_PRODUCTION_DIR, "generation-full")
    from webapp.services.task_queue import Task

    task = Task(
        task_id="2026-01-01T00-00-00+00-00__full_refresh__cafe",
        kind="full_refresh",
        args={},
        created_at="2026-01-01T00:00:00+00:00",
        state="success",
        output_dir=str(tmp_path / "runs" / "fr"),
    )
    output_dir = Path(task.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pipeline_summary.json").write_text(
        json.dumps({
            "status": "success",
            "results": [{"step": "derivative_refresh", "ok": True, "skipped": False}],
        }),
        encoding="utf-8",
    )
    worker._post_full_refresh(task)
    tiers = model_state.load()["tiers"]
    assert tiers["T3"]["last_run_at"] is not None
    assert tiers["T1"]["last_run_at"] is not None


def test_full_refresh_cadence_skip_does_not_refresh_t3(isolated_worker, tmp_path) -> None:
    worker, model_state, _ = isolated_worker
    _write_published_forecast(worker.LIVE_FORECAST_PRODUCTION_DIR, "generation-fast-only")
    from webapp.services.task_queue import Task

    output_dir = tmp_path / "runs" / "fast-only"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pipeline_summary.json").write_text(
        json.dumps({
            "status": "success",
            "results": [{"step": "derivative_refresh", "ok": True, "skipped": True}],
        }),
        encoding="utf-8",
    )
    task = Task(
        task_id="2026-01-01T00-00-00+00-00__full_refresh__fast",
        kind="full_refresh",
        args={},
        created_at="2026-01-01T00:00:00+00:00",
        state="success",
        output_dir=str(output_dir),
    )

    worker._post_full_refresh(task)

    tiers = model_state.load()["tiers"]
    assert tiers["T1"]["last_run_at"] is not None
    assert tiers["T2"]["last_run_at"] is not None
    assert tiers["T3"]["last_run_at"] is None


def _write_published_forecast(output_dir: Path, generation_id: str) -> None:
    from co_data_mingpan.artifact_generation import publish_generation

    source = output_dir.parent / f"source_{generation_id}"
    source.mkdir(parents=True, exist_ok=True)
    payload = {"generation_id": generation_id, "period": "2026135", "main": None, "exploration": []}
    daily = source / "daily_forecast.json"
    live = source / "live_forecast.json"
    daily.write_text(json.dumps(payload), encoding="utf-8")
    live.write_text(json.dumps({"generation_id": generation_id, "target_period": "2026135", "portfolio": {}}), encoding="utf-8")
    publish_generation({"daily_forecast.json": daily, "live_forecast.json": live}, output_dir, generation_id=generation_id)


# ---- A6: _post_register_run completes registry lineage for prediction runs ----

def _make_run_task(kind: str, output_dir: Path, *, state: str = "success"):
    from webapp.services.task_queue import Task
    output_dir.mkdir(parents=True, exist_ok=True)
    return Task(
        task_id=f"2026-01-01T00-00-00+00-00__{kind}__feedface",
        kind=kind, args={}, created_at="2026-01-01T00:00:00+00:00",
        state=state, output_dir=str(output_dir),
    )


def test_register_run_records_predict_as_shadow(isolated_worker, tmp_path) -> None:
    worker, _, registry = isolated_worker
    worker._post_register_run(_make_run_task("predict", tmp_path / "runs" / "p1"))
    reg = registry.load()
    arts = [a for a in reg["artifacts"] if a.get("channel") == "live_gbm_predict_run"]
    assert len(arts) == 1
    assert arts[0]["promotion_status"] == "shadow"
    # never auto-promote (G3): not pointed to by promoted_by_channel
    assert arts[0]["artifact_id"] not in reg.get("promoted_by_channel", {}).values()


def test_register_run_handles_full_refresh(isolated_worker, tmp_path) -> None:
    worker, _, registry = isolated_worker
    worker._post_register_run(_make_run_task("full_refresh", tmp_path / "runs" / "fr"))
    channels = {a["channel"] for a in registry.load()["artifacts"]}
    assert "full_refresh_run" in channels


def test_register_run_skips_kinds_with_own_hook(isolated_worker, tmp_path) -> None:
    """Retrain and derivative tasks register themselves; the generic hook must not
    create a duplicate generic lineage entry for them."""
    worker, _, registry = isolated_worker
    worker._post_register_run(_make_run_task("derivative_refresh", tmp_path / "runs" / "derivative"))
    worker._post_register_run(_make_run_task("retrain_verifier", tmp_path / "runs" / "verifier"))
    lineage = {"live_gbm_predict_run", "native_predict_run", "full_refresh_run"}
    assert not [a for a in registry.load()["artifacts"] if a.get("channel") in lineage]


def test_register_run_skips_failed_run(isolated_worker, tmp_path) -> None:
    worker, _, registry = isolated_worker
    worker._post_register_run(_make_run_task("predict", tmp_path / "runs" / "bad", state="failed"))
    assert not [a for a in registry.load()["artifacts"] if a.get("channel") == "live_gbm_predict_run"]
