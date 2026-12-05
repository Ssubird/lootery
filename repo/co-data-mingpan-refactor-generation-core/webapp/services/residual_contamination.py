"""Read-only view of the historical residual-ranking contamination audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from webapp.config import ROOT

AUDIT_PATH = ROOT / "reports" / "audit" / "stage35_natural_order_contamination.json"


def build(path: Path = AUDIT_PATH) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "path": _relative(path)}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise TypeError(f"contamination audit must be a JSON object: {path}")
    v55b = _string_list(payload.get("contaminated_v55b_directories"), "contaminated_v55b_directories")
    v57b = _string_list(payload.get("contaminated_v57b_directories"), "contaminated_v57b_directories")
    references = payload.get("all_references_across_reports") or {}
    if not isinstance(references, Mapping):
        raise TypeError("all_references_across_reports must be a JSON object")
    return {
        "exists": True,
        "path": _relative(path),
        "audit_date": str(payload.get("audit_date") or ""),
        "reason": str(payload.get("contamination_reason") or ""),
        "contaminated_memory_count": len(v55b),
        "contaminated_downstream_count": len(v57b),
        "referencing_artifact_count": sum(len(_string_list(value, str(key))) for key, value in references.items()),
    }


def _string_list(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{label} must be a list")
    return tuple(str(item) for item in value)


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)
