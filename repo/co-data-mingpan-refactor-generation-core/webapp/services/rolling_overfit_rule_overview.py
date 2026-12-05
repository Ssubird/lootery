"""View model and updater for the rolling overfit rule refresh."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from webapp.config import ROOT

STAGE_DIR = ROOT / "experiments" / "stage144_rolling_overfit_rule_refresh"
RUN_SCRIPT = STAGE_DIR / "run.py"
REPORT_PATH = STAGE_DIR / "rolling_overfit_rule_refresh.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"
UPDATE_LOG_PATH = STAGE_DIR / "update_log.json"
DATA_UPDATE_SCRIPT = ROOT / "scripts" / "run_data_update.py"
STAGE140_SCRIPT = ROOT / "experiments" / "stage140_forward_rule_pipeline" / "run.py"
STAGE145_SCRIPT = ROOT / "experiments" / "stage145_random_space_lab" / "run.py"
STAGE154_SCRIPT = ROOT / "experiments" / "stage154_hot_pool_rule_distillation" / "run.py"
STAGE162_SCRIPT = ROOT / "experiments" / "stage162_repeat_offset_dual_channel" / "run.py"
STAGE163_SCRIPT = ROOT / "experiments" / "stage163_dual_channel_sensitivity" / "run.py"
STAGE164_SCRIPT = ROOT / "experiments" / "stage164_rolling_param_consensus" / "run.py"
STAGE165_SCRIPT = ROOT / "experiments" / "stage165_neighbor_chase_recovery_gate" / "run.py"
STAGE166_SCRIPT = ROOT / "experiments" / "stage166_neighbor_offset_sixcode_sweep" / "run.py"

STEP_TIMEOUT_SECONDS = None
TOP_RULE_LIMIT = 10
FIRE_LIMIT = 8


@dataclass(frozen=True)
class CommandSpec:
    name: str
    command: tuple[str, ...]
    timeout_seconds: int | None


@dataclass(frozen=True)
class CommandResult:
    name: str
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float


class RollingOverfitUpdateError(RuntimeError):
    """Raised when the rolling overfit updater fails visibly."""


def build() -> dict[str, Any]:
    if not REPORT_PATH.exists():
        return {
            "exists": False,
            "report_path": _relative(REPORT_PATH),
            "run_script": _relative(RUN_SCRIPT),
            "update_log": _load_update_log(),
        }
    payload = _load_report()
    outputs = payload.get("outputs") or {}
    return {
        "exists": True,
        "report_path": _relative(REPORT_PATH),
        "summary_path": _relative(SUMMARY_PATH) if SUMMARY_PATH.exists() else "",
        "run_script": _relative(RUN_SCRIPT),
        "updated_at": _mtime(REPORT_PATH),
        "latest_settled": payload.get("latest_settled") or {},
        "target": payload.get("target") or {},
        "config": payload.get("config") or {},
        "pool12": _ticket_view("pool12", outputs.get("pool12")),
        "direct6": _ticket_view("direct6", outputs.get("direct6")),
        "cover": _cover_rows(outputs.get("cover")),
        "top_rules": _top_rule_rows(payload.get("top_rules")),
        "current_fire": _current_fire_rows(payload.get("current_rule_fire")),
        "in_sample": payload.get("in_sample_overfit") or {},
        "universe": _universe_view(payload.get("current_universe")),
        "update_log": _load_update_log(),
    }


ProgressCallback = Callable[[int, int, CommandSpec], None]


def update_steps(*, include_data_update: bool = True) -> tuple[CommandSpec, ...]:
    data_step = (
        CommandSpec("update_data", (sys.executable, str(DATA_UPDATE_SCRIPT), "--skip-legacy"), STEP_TIMEOUT_SECONDS),
    )
    rule_steps = (
        CommandSpec("stage140_refresh", (sys.executable, str(STAGE140_SCRIPT)), STEP_TIMEOUT_SECONDS),
        CommandSpec("stage144_refit", (sys.executable, str(RUN_SCRIPT)), STEP_TIMEOUT_SECONDS),
        CommandSpec("stage145_random_space", (sys.executable, str(STAGE145_SCRIPT)), STEP_TIMEOUT_SECONDS),
        CommandSpec("stage154_rule_distill", (sys.executable, str(STAGE154_SCRIPT)), STEP_TIMEOUT_SECONDS),
        CommandSpec("stage162_repeat_offset", (sys.executable, str(STAGE162_SCRIPT)), STEP_TIMEOUT_SECONDS),
        CommandSpec("stage163_sensitivity", (sys.executable, str(STAGE163_SCRIPT)), STEP_TIMEOUT_SECONDS),
        CommandSpec("stage164_param_consensus", (sys.executable, str(STAGE164_SCRIPT)), STEP_TIMEOUT_SECONDS),
        CommandSpec("stage165_recovery_gate", (sys.executable, str(STAGE165_SCRIPT)), STEP_TIMEOUT_SECONDS),
        CommandSpec("stage166_neighbor_sixcode", (sys.executable, str(STAGE166_SCRIPT)), STEP_TIMEOUT_SECONDS),
    )
    if include_data_update:
        return data_step + rule_steps
    return rule_steps


def run_update(
    progress: ProgressCallback | None = None,
    *,
    include_data_update: bool = True,
) -> list[CommandResult]:
    steps = update_steps(include_data_update=include_data_update)
    results: list[CommandResult] = []
    for index, step in enumerate(steps, start=1):
        if progress is not None:
            progress(index, len(steps), step)
        result = _run_command(step)
        results.append(result)
        _write_update_log(results)
        if result.returncode != 0:
            raise RollingOverfitUpdateError(_failure_message(result))
    return results


def _run_command(spec: CommandSpec) -> CommandResult:
    started = datetime.now()
    completed = subprocess.run(
        spec.command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="backslashreplace",
        env=_command_env(),
        timeout=spec.timeout_seconds,
        check=False,
    )
    duration = (datetime.now() - started).total_seconds()
    return CommandResult(spec.name, spec.command, completed.returncode, completed.stdout, completed.stderr, duration)


def _command_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _write_update_log(results: list[CommandResult]) -> None:
    payload = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "steps": [_command_payload(row) for row in results],
    }
    UPDATE_LOG_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _command_payload(row: CommandResult) -> dict[str, Any]:
    stdout = row.stdout or ""
    stderr = row.stderr or ""
    return {
        "name": row.name,
        "command": list(row.command),
        "returncode": row.returncode,
        "duration_seconds": round(row.duration_seconds, 3),
        "stdout": stdout,
        "stderr": stderr,
        "warnings": _warning_lines(stdout + "\n" + stderr),
    }


def _warning_lines(text: str) -> list[str]:
    keys = ("warning", "refusing", "stale", "error")
    return [line for line in text.splitlines() if any(key in line.lower() for key in keys)]


def _load_report() -> dict[str, Any]:
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def _load_update_log() -> dict[str, Any]:
    if not UPDATE_LOG_PATH.exists():
        return {}
    return json.loads(UPDATE_LOG_PATH.read_text(encoding="utf-8"))


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def _ticket_view(name: str, numbers: Any) -> dict[str, Any]:
    values = _number_strings(numbers)
    return {"name": name, "numbers": _number_cells(values), "copy_text": " ".join(values), "size": len(values)}


def _cover_rows(cover: Any) -> list[dict[str, Any]]:
    if not isinstance(cover, dict):
        return []
    rows = []
    for name, tickets in cover.items():
        if not isinstance(tickets, list):
            continue
        rows.append({"name": name, "tickets": [_ticket_view(str(index), ticket) for index, ticket in enumerate(tickets, start=1)]})
    return rows


def _top_rule_rows(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    return [row for row in rows[:TOP_RULE_LIMIT] if isinstance(row, dict)]


def _current_fire_rows(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    return [_current_fire_row(row) for row in rows[:FIRE_LIMIT] if isinstance(row, dict)]


def _current_fire_row(row: dict[str, Any]) -> dict[str, Any]:
    selected = _number_strings(row.get("selected"))
    return {
        "rank": row.get("rank"),
        "label": row.get("label") or "",
        "selected": _number_cells(selected),
        "copy_text": " ".join(selected),
        "metrics": row.get("metrics") or {},
    }


def _universe_view(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    numbers = _number_strings(payload.get("numbers"))
    return {
        "numbers": _number_cells(numbers),
        "copy_text": " ".join(numbers),
        "anchors": payload.get("anchors") or [],
        "derived": payload.get("derived") or [],
    }


def _number_strings(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [f"{int(value):02d}" for value in values]


def _number_cells(numbers: list[str]) -> list[dict[str, Any]]:
    return [{"value": number, "hit": False} for number in numbers]


def _failure_message(result: CommandResult) -> str:
    command = " ".join(result.command)
    parts = [f"{result.name} failed with code {result.returncode}: {command}"]
    if result.stdout.strip():
        parts.append(f"stdout:\n{result.stdout.strip()}")
    if result.stderr.strip():
        parts.append(f"stderr:\n{result.stderr.strip()}")
    return "\n\n".join(parts)
