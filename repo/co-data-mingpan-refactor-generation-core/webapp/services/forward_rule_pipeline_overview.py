"""View model and updater for the Stage140 forward rule pipeline page."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from webapp.config import ROOT

STAGE_DIR = ROOT / "experiments" / "stage140_forward_rule_pipeline"
RUN_SCRIPT = STAGE_DIR / "run.py"
REPORT_PATH = STAGE_DIR / "forward_rule_pipeline.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"
UPDATE_TIMEOUT_SECONDS = 60
TOP_CANDIDATE_LIMIT = 20
TOP_ANCHOR_LIMIT = 12


@dataclass(frozen=True)
class UpdateResult:
    command: tuple[str, ...]
    stdout: str
    stderr: str


class PipelineUpdateError(RuntimeError):
    """Raised when the Stage140 updater fails visibly."""


def build() -> dict[str, Any]:
    """Load the latest Stage140 report into a template-friendly view model."""
    if not REPORT_PATH.exists():
        return {
            "exists": False,
            "report_path": _relative(REPORT_PATH),
            "run_script": _relative(RUN_SCRIPT),
        }
    payload = _load_report()
    comparison = payload.get("comparison") or {}
    outputs = _output_rows(payload.get("outputs"), comparison)
    return {
        "exists": True,
        "report_path": _relative(REPORT_PATH),
        "summary_path": _relative(SUMMARY_PATH) if SUMMARY_PATH.exists() else "",
        "run_script": _relative(RUN_SCRIPT),
        "updated_at": _mtime(REPORT_PATH),
        "target": payload.get("target") or {},
        "rulebook": _rulebook_rows(payload.get("rulebook") or {}),
        "outputs": outputs,
        "primary_output": _find_output(outputs, "rule_pool16"),
        "comparison": _comparison_view(comparison),
        "previous_references": _reference_rows(comparison.get("previous_references")),
        "candidates": _candidate_rows(payload.get("derived_candidates")),
        "anchors": _anchor_rows(payload.get("anchor_pool")),
        "line_pools": _line_pool_rows(payload.get("line_pools")),
    }


def run_update() -> UpdateResult:
    """Run the fixed Stage140 process once and expose any failure."""
    if not RUN_SCRIPT.exists():
        raise FileNotFoundError(RUN_SCRIPT)
    command = (sys.executable, str(RUN_SCRIPT))
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=UPDATE_TIMEOUT_SECONDS,
        check=False,
    )
    result = UpdateResult(command=command, stdout=completed.stdout, stderr=completed.stderr)
    if completed.returncode != 0:
        raise PipelineUpdateError(_failure_message(completed.returncode, result))
    return result


def _load_report() -> dict[str, Any]:
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def _rulebook_rows(rulebook: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"label": "原池分", "value": str(rulebook.get("anchor_score") or "")},
        {"label": "极端共识", "value": str(rulebook.get("seed_only_rule") or "")},
        {"label": "状态原号", "value": str(rulebook.get("state_original_rule") or "")},
        {"label": "补池打分", "value": str(rulebook.get("candidate_score") or "")},
    ]


def _output_rows(outputs: Any, comparison: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(outputs, list):
        return []
    hits_by_name = _hits_by_name(comparison.get("outputs"))
    rows = []
    for row in outputs:
        if not isinstance(row, dict):
            continue
        hit_payload = hits_by_name.get(str(row.get("name")), {})
        rows.append(_output_row(row, hit_payload))
    return rows


def _hits_by_name(rows: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list):
        return {}
    return {str(row.get("name")): row for row in rows if isinstance(row, dict)}


def _output_row(row: dict[str, Any], hit_payload: dict[str, Any]) -> dict[str, Any]:
    numbers = _number_strings(row.get("numbers"))
    hits = set(_number_strings(hit_payload.get("hits")))
    return {
        "name": row.get("name") or "",
        "label": _view_label(str(row.get("name") or "")),
        "numbers": _number_cells(numbers, hits),
        "copy_text": " ".join(numbers),
        "rationale": row.get("rationale") or "",
        "size": hit_payload.get("size") or len(numbers),
        "hit_count": hit_payload.get("hit_count"),
        "hits": sorted(hits),
    }


def _view_label(name: str) -> str:
    labels = {
        "original_pool12": "原池12",
        "rule_pool12": "规则池12",
        "rule_pool16": "规则池16",
        "balanced6": "平衡6码",
        "supplement_probe6": "纯补号6",
        "source_quota6": "来源配额6",
    }
    return labels.get(name, name)


def _number_strings(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [f"{int(value):02d}" for value in values]


def _number_cells(numbers: list[str], hits: set[str]) -> list[dict[str, Any]]:
    return [{"value": number, "hit": number in hits} for number in numbers]


def _find_output(outputs: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for row in outputs:
        if row.get("name") == name:
            return row
    return None


def _comparison_view(comparison: dict[str, Any]) -> dict[str, Any]:
    status = comparison.get("status") or "not_configured"
    draw = _number_strings(comparison.get("draw"))
    return {
        "status": status,
        "period": comparison.get("period") or "",
        "date": comparison.get("date") or "",
        "draw": _number_cells(draw, set(draw)),
        "has_draw": status == "settled_draw_configured",
    }


def _reference_rows(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    return [_reference_row(row) for row in rows if isinstance(row, dict)]


def _reference_row(row: dict[str, Any]) -> dict[str, Any]:
    numbers = _number_strings(row.get("numbers"))
    hits = set(_number_strings(row.get("hits")))
    return {
        "name": row.get("name") or "",
        "numbers": _number_cells(numbers, hits),
        "hit_count": row.get("hit_count"),
        "size": row.get("size") or len(numbers),
    }


def _candidate_rows(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    return [_candidate_row(row) for row in rows[:TOP_CANDIDATE_LIMIT] if isinstance(row, dict)]


def _candidate_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "number": f"{int(row.get('number') or 0):02d}",
        "score": float(row.get("score") or 0.0),
        "sources": row.get("sources") or [],
    }


def _anchor_rows(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    return [row for row in rows[:TOP_ANCHOR_LIMIT] if isinstance(row, dict)]


def _line_pool_rows(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _failure_message(returncode: int, result: UpdateResult) -> str:
    command = " ".join(result.command)
    parts = [f"Stage140 update failed with code {returncode}: {command}"]
    if result.stdout.strip():
        parts.append(f"stdout:\n{result.stdout.strip()}")
    if result.stderr.strip():
        parts.append(f"stderr:\n{result.stderr.strip()}")
    return "\n\n".join(parts)
