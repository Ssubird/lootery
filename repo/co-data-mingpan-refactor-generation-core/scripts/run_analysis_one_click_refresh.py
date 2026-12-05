#!/usr/bin/env python3
"""Run the production analysis mainline refresh chain."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.artifact_generation import (  # noqa: E402
    generation_token,
    publish_generation,
    validate_published_generation,
)
from co_data_mingpan.evaluation.refresh_fingerprint import (  # noqa: E402
    code_fingerprint,
    data_fingerprint,
)
from co_data_mingpan.run_progress import write_progress  # noqa: E402
from co_data_mingpan.evaluation.experiment_manifest import new_manifest, sha256_file, write_immutable_manifest  # noqa: E402

SUMMARY_FILENAME = "analysis_one_click_refresh_summary.json"

ARTIFACT_VALIDITY_ENDPOINT = "artifact-validity"
ARTIFACT_VALIDITY_DECISION = "not-an-evidence-claim"
MANIFEST_DIRECTORY = "manifests"
SHADOW_EVIDENCE_REPORT_BASENAME = "shadow_evidence_report"
SHADOW_EVIDENCE_FIXED_DIR = ROOT / "reports" / "shadow_evidence"
ARCHIVE_ROOT = ROOT / "reports" / "archive"


@dataclass(frozen=True)
class RefreshStep:
    name: str
    label: str
    script: str
    output_name: str
    summary_name: str
    extra_args: tuple[str, ...] = ()
    required: bool = True
    dependency_extra: str = "base"
    failure_policy: str = "abort"


PRODUCTION_REFRESH_STEPS = (
    RefreshStep(
        name="full_refresh",
        label="主页一键全更新",
        script="scripts/run_full_refresh.py",
        output_name="_full_refresh",
        summary_name="pipeline_summary.json",
        extra_args=("--reuse-fresh-derivatives",),
    ),
    RefreshStep(
        name="ssq_antipopularity",
        label="双色球反流行度出票与守号跟踪",
        script="scripts/run_ssq_update.py",
        output_name="_ssq",
        summary_name="ssq_summary.json",
        # The export lives on a third-party host and the hold file is local state; neither
        # may ever abort the Keno8 production refresh.
        required=False,
        failure_policy="record-and-continue",
    ),
)

PRODUCTION_REFRESH_WITH_MODEL_STEPS = (
    RefreshStep(
        name="full_refresh",
        label="主页一键全更新 + 重训基模",
        script="scripts/run_full_refresh.py",
        output_name="_full_refresh",
        summary_name="pipeline_summary.json",
        extra_args=("--reuse-fresh-derivatives", "--retrain-model"),
    ),
    RefreshStep(
        name="ssq_antipopularity",
        label="双色球反流行度出票与守号跟踪",
        script="scripts/run_ssq_update.py",
        output_name="_ssq",
        summary_name="ssq_summary.json",
        required=False,
        failure_policy="record-and-continue",
    ),
)

SHADOW_REFRESH_STEPS = (
    RefreshStep(
        name="surface_non_inferiority",
        label="ScoreSurface 四线非劣审计",
        script="scripts/run_surface_non_inferiority.py",
        output_name="_surface_non_inferiority",
        summary_name="surface_non_inferiority.json",
        required=False,
        dependency_extra="ml",
        failure_policy="record-and-continue",
    ),
    RefreshStep(
        name="source_anchor_pipeline",
        label="source anchor pipeline full37 增量",
        script="scripts/run_source_anchor_pipeline.py",
        output_name="_source_anchor_pipeline",
        summary_name="source_anchor_pipeline.json",
        extra_args=("--target-count", "37", "--publish-fixed", "--reuse-published"),
        required=False,
        failure_policy="record-and-continue",
    ),
    RefreshStep(
        name="focused_anchor_model",
        label="focused anchor model top2",
        script="scripts/run_focused_anchor_model.py",
        output_name="_focused_anchor_model",
        summary_name="focused_anchor_model.json",
        extra_args=("--publish-fixed",),
        required=False,
        failure_policy="record-and-continue",
    ),
    RefreshStep(
        name="shadow_evidence",
        label="shadow evidence 母票6 + 邻位变形票6",
        script="scripts/run_shadow_evidence.py",
        output_name="_shadow_evidence",
        summary_name="shadow_evidence_report.json",
        required=False,
        failure_policy="record-and-continue",
    ),
    RefreshStep(
        name="anchor_compression_shadow",
        label="锚点区域压缩影子6码",
        script="scripts/run_anchor_compression_experiment.py",
        output_name="_anchor_compression_shadow",
        summary_name="report.json",
        extra_args=("--publish-fixed",),
        required=False,
        dependency_extra="ml",
        failure_policy="record-and-continue",
    ),
    RefreshStep(
        name="deep_anchor_residual_shadow",
        label="深度锚点偏移影子",
        script="scripts/run_deep_anchor_residual_experiment.py",
        output_name="_deep_anchor_residual_shadow",
        summary_name="report.json",
        extra_args=("--publish-fixed",),
        required=False,
        dependency_extra="deep",
        failure_policy="record-and-continue",
    ),
    RefreshStep(
        name="adaptive_anchor_system_shadow",
        label="Gen2 自适应区域锚点影子",
        script="scripts/run_adaptive_anchor_system.py",
        output_name="_adaptive_anchor_system_shadow",
        summary_name="report.json",
        extra_args=("--publish-fixed",),
        required=False,
        dependency_extra="ml",
        failure_policy="record-and-continue",
    ),
)

RESEARCH_REFRESH_STEPS = (
    RefreshStep(
        name="randomness_aware_source_audit",
        label="源头随机性校准",
        script="scripts/run_randomness_aware_source_audit.py",
        output_name="_randomness_aware_source_audit",
        summary_name="report.json",
        extra_args=("--publish-fixed",),
        dependency_extra="ml",
    ),
    RefreshStep(
        name="adaptive_anchor_portfolio",
        label="Gen2 中心偏移两票优化",
        script="scripts/run_adaptive_anchor_portfolio.py",
        output_name="_adaptive_anchor_portfolio",
        summary_name="report.json",
        extra_args=("--publish-fixed",),
        required=False,
        dependency_extra="ml",
        failure_policy="record-and-continue",
    ),
    RefreshStep(
        name="adaptive_anchor_validation",
        label="Gen2 多窗口稳健性验证",
        script="scripts/run_adaptive_anchor_validation.py",
        output_name="_adaptive_anchor_validation",
        summary_name="report.json",
        extra_args=("--publish-fixed",),
        required=False,
        dependency_extra="ml",
        failure_policy="record-and-continue",
    ),
)

REFRESH_MODES = {
    "production_refresh": PRODUCTION_REFRESH_STEPS,
    "production_refresh_with_model": PRODUCTION_REFRESH_WITH_MODEL_STEPS,
    "shadow_refresh": SHADOW_REFRESH_STEPS,
    "research_refresh": RESEARCH_REFRESH_STEPS,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh only artifacts consumed by the analysis mainline.")
    parser.add_argument("--output-dir", type=Path, required=True, help="runtime task output directory")
    parser.add_argument("--mode", choices=tuple(REFRESH_MODES), default="production_refresh")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    steps = REFRESH_MODES[args.mode]
    for index, step in enumerate(steps, start=1):
        write_progress(args.output_dir, step=index, total=len(steps), label=step.label)
        result = _run_step(step, args.output_dir, mode=args.mode)
        results.append(asdict(result))
        _write_summary(args.output_dir, results, _required_steps_ok(results))
        if not result.ok and step.required:
            write_progress(
                args.output_dir,
                step=index,
                total=len(steps),
                label=f"{step.label} 失败",
                phase="failed",
            )
            _write_manifest(
                args.output_dir,
                results,
                decision=ARTIFACT_VALIDITY_DECISION,
                decision_reason=f"required step failed: {step.name}",
                mode=args.mode,
            )
            return result.exit_code or 1
        if not result.ok:
            print(f"[NONPRODUCTION FAILED] {step.name}: recorded and continuing")
    write_progress(
        args.output_dir,
        step=len(steps),
        total=len(steps),
        label=f"{args.mode} 完成",
        phase="done",
    )
    nonproduction_failures = [
        row["name"] for row in results if not row["required"] and not row["ok"]
    ]
    partial = bool(nonproduction_failures)
    _write_summary(args.output_dir, results, not partial)
    manifest, manifest_path = _write_manifest(
        args.output_dir,
        results,
        decision=ARTIFACT_VALIDITY_DECISION,
        decision_reason=f"{args.mode} completed; nonproduction status recorded",
        mode=args.mode,
    )
    if _shadow_evidence_succeeded(args.mode, results):
        _publish_shadow_outputs(args.output_dir, manifest)
    if _should_publish_stable_pointer(args.mode):
        _publish_stable_pointer(manifest, manifest_path)
    if partial:
        print(
            f"[PARTIAL] {args.mode}: {len(nonproduction_failures)} step(s) failed -> "
            f"{nonproduction_failures}. These are recorded as optional, but the mode's"
            " outputs are incomplete; see the per-step validation_error above."
        )
        hint = _blocked_prerequisite_hint(args.mode)
        if hint:
            print(f"[BLOCKED] {hint}")
    print(
        json.dumps(
            {
                "ok": not partial,
                "partial": partial,
                "nonproduction_failures": nonproduction_failures,
                "steps": results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    # Honesty rule: a user-triggered research refresh that produced nothing usable
    # must not settle as a green task. Previously it printed "ok": true and exited 0
    # while two of three steps had exit_code 1 — the dashboard button looked fine and
    # nothing had been refreshed. shadow_refresh keeps its tolerant exit because its
    # steps are exploratory by design and it has no button.
    if partial and args.mode in STRICT_MODES:
        return 1
    return 0


# Modes whose failure must surface in the task state, not just in the payload.
STRICT_MODES = frozenset({"research_refresh"})

# Artifacts the research mode consumes but cannot produce itself. They are written
# by the ``shadow_refresh`` mode of this same script, which has no task kind and no
# button, so a fresh checkout cannot satisfy them. Naming the producer here turns a
# bare FileNotFoundError into an actionable message.
RESEARCH_PREREQUISITES: tuple[tuple[str, str], ...] = (
    (
        "reports/deep_anchor_residual/report.json",
        "scripts/run_deep_anchor_residual_experiment.py --publish-fixed "
        "(needs reports/source_anchor_pipeline/source_anchor_pipeline.json first: "
        "scripts/run_source_anchor_pipeline.py --target-count 37 --publish-fixed)",
    ),
)


def _blocked_prerequisite_hint(mode: str) -> str | None:
    """Name the first missing input a research refresh cannot produce itself."""
    if mode != "research_refresh":
        return None
    missing = [
        f"{relative} <- {producer}"
        for relative, producer in RESEARCH_PREREQUISITES
        if not (ROOT / relative).exists()
    ]
    if not missing:
        return None
    return "research refresh is missing prerequisite artifacts: " + "; ".join(missing)


@dataclass(frozen=True)
class StepResult:
    name: str
    command: list[str]
    output_dir: str
    summary_path: str
    summary_exists: bool
    summary_valid: bool
    validation_error: str | None
    exit_code: int
    elapsed_seconds: float
    ok: bool
    required: bool
    dependency_extra: str
    failure_policy: str


def _run_step(step: RefreshStep, parent_output_dir: Path, *, mode: str) -> StepResult:
    child_output_dir = parent_output_dir / step.output_name
    command = [sys.executable, step.script, "--output-dir", str(child_output_dir), *step.extra_args]
    started = time.time()
    print(f"\n========== [{step.name}] {step.label} ==========")
    print("$ " + " ".join(command))
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        env=_child_env(mode),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = round(time.time() - started, 1)
    if completed.returncode != 0 and completed.stderr:
        print("--- stderr ---")
        print(completed.stderr[-4000:])
    _write_child_log(
        parent_output_dir,
        step=step,
        completed=completed,
        elapsed_seconds=elapsed,
    )
    summary_path = child_output_dir / step.summary_name
    expected_target: str | None = None
    target_error: str | None = None
    # A failed child often means predict data was never created. Do not let
    # validating that missing downstream artifact hide the child's real error.
    if completed.returncode == 0:
        try:
            expected_target = _expected_target_period()
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            target_error = f"expected_target_unavailable:{exc}"
    summary_valid, validation_error = _validate_summary(
        summary_path,
        expected_target=expected_target,
        require_target=step.required,
    )
    # Only a *required* step needs the predict-data target to exist. Research steps
    # do not consume it, so a missing predict-data file must not turn their
    # successful run into a red ✗ (that false negative is how step 1 of the
    # research refresh ended up reported as failed while it had actually finished).
    if target_error and step.required:
        summary_valid = False
        validation_error = target_error
    elif target_error:
        validation_error = f"{validation_error or 'ok'}; {target_error} (ignored: step is optional)"
    ok = completed.returncode == 0 and summary_valid
    return StepResult(
        name=step.name,
        command=command,
        output_dir=str(child_output_dir),
        summary_path=str(summary_path),
        summary_exists=summary_path.exists(),
        summary_valid=summary_valid,
        validation_error=validation_error,
        exit_code=completed.returncode,
        elapsed_seconds=elapsed,
        ok=ok,
        required=step.required,
        dependency_extra=step.dependency_extra,
        failure_policy=step.failure_policy,
    )


def _validate_summary(
    path: Path,
    *,
    expected_target: str | None = None,
    require_target: bool = False,
) -> tuple[bool, str | None]:
    if not path.exists():
        return False, "summary_missing"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"summary_invalid_json:{exc}"
    if not isinstance(payload, dict):
        return False, "summary_not_object"
    if not payload:
        return False, "summary_empty"
    if payload.get("status") == "failed":
        failed_step = str(payload.get("failed_step") or "unknown")
        return False, f"child_pipeline_failed:{failed_step}"
    target = _extract_target_period(payload)
    if require_target and not target:
        return False, "summary_target_missing"
    if expected_target and target and target != expected_target:
        return False, f"summary_target_mismatch:expected={expected_target},actual={target}"
    return True, None


def _extract_target_period(payload: dict) -> str | None:
    direct = payload.get("target_period")
    if direct:
        return str(direct)
    target = payload.get("target")
    if isinstance(target, dict) and target.get("period"):
        return str(target["period"])
    if target and not isinstance(target, dict):
        return str(target)
    scope = payload.get("data_scope") or {}
    if isinstance(scope, dict) and scope.get("current_target_period"):
        return str(scope["current_target_period"])
    current = payload.get("current") or {}
    if isinstance(current, dict):
        value = current.get("target_period") or current.get("period") or current.get("target")
        if value:
            return str(value)
    return None


def _expected_target_period() -> str:
    path = ROOT / "data" / "predict" / "keno8_predict_data.json"
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"predict data must be a non-empty list: {path}")
    last_row = payload[-1]
    if not isinstance(last_row, dict) or not last_row.get("period"):
        raise ValueError(f"last predict row has no period: {path}")
    return str(last_row["period"])


def _required_steps_ok(results: list[dict]) -> bool:
    return all(bool(row["ok"]) for row in results if bool(row["required"]))


def _child_env(mode: str) -> dict[str, str]:
    env = dict(os.environ)
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path + os.pathsep + env.get("PYTHONPATH", "")
    if mode in {"research_refresh", "shadow_refresh"}:
        # These pipelines are explicitly non-production.  Their reports must
        # still be reproducible after a signal is falsified, with the guard
        # warning preserved in stderr rather than aborting the scan.
        env["LOTTERYGPT_RUN_GUARD"] = "off"
    return env


def _write_child_log(
    output_dir: Path,
    *,
    step: RefreshStep,
    completed: subprocess.CompletedProcess[str],
    elapsed_seconds: float,
) -> None:
    log_path = output_dir / "analysis_one_click_refresh.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n========== {_now()} step={step.name} ==========\n")
        handle.write(f"exit={completed.returncode} elapsed={elapsed_seconds:.1f}s\n")
        handle.write("--- stdout ---\n")
        handle.write(completed.stdout or "")
        if completed.stderr:
            handle.write("\n--- stderr ---\n")
            handle.write(completed.stderr)
            handle.write("\n")


def _write_summary(output_dir: Path, results: list[dict], ok: bool) -> None:
    payload = {"ok": ok, "generated_at": _now(), "steps": results}
    (output_dir / SUMMARY_FILENAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_manifest(
    output_dir: Path,
    results: list[dict],
    *,
    decision: str,
    decision_reason: str,
    mode: str,
) -> tuple[dict, Path]:
    history_path = ROOT / "data" / "raw" / "keno8_history.json"
    predict_path = ROOT / "data" / "predict" / "keno8_predict_data.json"
    next_chart_path = ROOT / "data" / "predict" / "keno8_next_chart.json"
    config_path = ROOT / "config" / "keno8.yaml"
    history_payload = _read_json_if_available(history_path)
    history = (
        [row for row in history_payload if isinstance(row, dict)]
        if isinstance(history_payload, list)
        else []
    )
    predict_payload = _read_json_if_available(predict_path)
    next_chart = _read_json_if_available(next_chart_path)
    target_row = predict_payload[-1] if isinstance(predict_payload, list) and predict_payload else next_chart
    target_period = str(target_row.get("period") or "unknown") if isinstance(target_row, dict) else "unknown"
    history_periods = [str(row["period"]) for row in history if row.get("period")]
    trained_through = max(history_periods, key=int) if history_periods else "unknown"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    status = "completed" if _required_steps_ok(results) else "failed"
    experiment_id = f"refresh-{target_period}-{status}-{timestamp}"
    science = _manifest_science(mode, results, history)
    try:
        data_snapshot_sha = data_fingerprint(mode)
    except FileNotFoundError:
        # A failed first refresh may not have produced all fingerprint inputs.
        data_snapshot_sha = "unknown"
    manifest = new_manifest(
        experiment_id,
        artifact_id=experiment_id,
        target_period=target_period,
        trained_through=trained_through,
        code_sha=code_fingerprint(),
        data_snapshot_sha=data_snapshot_sha,
        config_sha=sha256_file(config_path),
        primary_endpoint=ARTIFACT_VALIDITY_ENDPOINT,
        decision=decision,
        decision_reason=decision_reason,
        upstream_artifact_hashes={row["name"]: sha256_file(Path(row["summary_path"])) for row in results if row.get("summary_valid")},
        **science,
    )
    manifest_path = output_dir / MANIFEST_DIRECTORY / experiment_id / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=False)
    write_immutable_manifest(manifest_path, manifest)
    return manifest.payload(), manifest_path


def _read_json_if_available(path: Path) -> object | None:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None


def _manifest_science(mode: str, results: list[dict], history: list[dict]) -> dict[str, object]:
    if mode != "shadow_refresh":
        return {}
    row = next(
        (item for item in results if item["name"] == "shadow_evidence" and item.get("summary_valid")),
        None,
    )
    if row is None:
        return {}
    payload = json.loads(Path(row["summary_path"]).read_text(encoding="utf-8"))
    evidence = payload.get("evidence") or {}
    periods = tuple(sorted((str(item["period"]) for item in history), key=int))
    lockbox = periods[-120:]
    development = periods[:-120]
    return {
        "hypothesis": "preregistered seed6 ticket policy exceeds its matched fixed-ticket null",
        "candidate_family": str(evidence.get("policy_id") or "ticket_policy_seed6_v1"),
        "candidate_count": int(evidence["candidate_count"]),
        "development_periods": development,
        "holdout_periods": lockbox,
        "lockbox_periods": lockbox,
        "primary_endpoint": "seed6-forward-hits-vs-matched-null",
        "null_model": str(evidence["null_id"]),
        "selection_rule": "frozen-rule-fingerprint-forward-only",
        "decision": str(evidence["status"]),
        "decision_reason": ",".join(evidence.get("failed_checks") or []) or "all evidence rules passed",
    }


def _should_publish_stable_pointer(mode: str) -> bool:
    return mode in ("production_refresh", "production_refresh_with_model")


def _shadow_evidence_succeeded(mode: str, results: list[dict]) -> bool:
    return mode == "shadow_refresh" and any(
        row["name"] == "shadow_evidence" and bool(row["ok"])
        for row in results
    )


def _publish_shadow_outputs(output_dir: Path, manifest: dict) -> None:
    source_dir = output_dir / "_shadow_evidence"
    target_period = str(manifest["target_period"])
    destinations = (
        ARCHIVE_ROOT / target_period / "shadow_evidence",
        SHADOW_EVIDENCE_FIXED_DIR,
    )
    for destination in destinations:
        _publish_shadow_evidence_generation(source_dir, destination)


def _publish_shadow_evidence_generation(source_dir: Path, destination: Path) -> None:
    source_basename = SHADOW_EVIDENCE_REPORT_BASENAME
    files = {
        f"{SHADOW_EVIDENCE_REPORT_BASENAME}.json": source_dir / f"{source_basename}.json",
        f"{SHADOW_EVIDENCE_REPORT_BASENAME}.md": source_dir / f"{source_basename}.md",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"validated shadow evidence artifacts missing: {missing}")
    generation_id = _shadow_evidence_generation_id(files)
    destination.mkdir(parents=True, exist_ok=True)
    sources = _generation_sources(source_dir, files, generation_id)
    try:
        publish_generation(sources, destination, generation_id=generation_id)
        validate_published_generation(destination, tuple(files))
    finally:
        for source in sources.values():
            source.unlink(missing_ok=True)


def _shadow_evidence_generation_id(files: dict[str, Path]) -> str:
    json_path = files[f"{SHADOW_EVIDENCE_REPORT_BASENAME}.json"]
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    payload.pop("generation_id", None)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    markdown = files[f"{SHADOW_EVIDENCE_REPORT_BASENAME}.md"].read_bytes()
    digest = hashlib.sha256(canonical.encode("utf-8") + b"\x00" + markdown)
    return f"shadow-evidence:{digest.hexdigest()}"


def _generation_sources(
    source_dir: Path,
    files: dict[str, Path],
    generation_id: str,
) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    for filename, source in files.items():
        temporary = source_dir / f".{filename}.{generation_token(generation_id)}.source"
        shutil.copy2(source, temporary)
        if filename.endswith(".json"):
            payload = json.loads(temporary.read_text(encoding="utf-8"))
            payload["generation_id"] = generation_id
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
        sources[filename] = temporary
    return sources


def _publish_stable_pointer(manifest: dict, manifest_path: Path) -> None:
    stable_dir = ROOT / "reports" / "stable"
    stable_dir.mkdir(parents=True, exist_ok=True)
    pointer = {
        "schema_version": manifest["schema_version"],
        "artifact_id": manifest["artifact_id"],
        "target_period": manifest["target_period"],
        "manifest_path": os.path.relpath(manifest_path.resolve(), ROOT),
        "published_at": _now(),
    }
    temporary = stable_dir / "analysis_refresh.json.tmp"
    temporary.write_text(json.dumps(pointer, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, stable_dir / "analysis_refresh.json")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


if __name__ == "__main__":
    raise SystemExit(main())
