"""Compact view of source evidence after correcting for the random null."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from webapp.config import ROOT

REPORT_PATH = ROOT / "reports" / "randomness_aware_source_audit" / "report.json"


def build() -> dict[str, Any]:
    if not REPORT_PATH.exists():
        return {"exists": False, "path": relative(REPORT_PATH)}
    payload = json.loads(REPORT_PATH.read_text(encoding="utf-8-sig"))
    current = payload.get("current") or {}
    selection = payload.get("selection") or {}
    audits = {int(row.get("window") or 0): row for row in payload.get("audits") or []}
    return {
        "exists": True,
        "target_period": current.get("target_period") or "",
        "decision": current.get("decision") or "abstain",
        "verdict": (payload.get("verdict") or {}).get("randomness_aware_weighting") or "observe",
        "weights": weight_rows(current.get("weights") or {}),
        "shrink_pool": number_cells(current.get("shrink_pool12") or []),
        "equal_pool": number_cells(current.get("equal_pool12") or []),
        "recent": audit_view(audits.get(40) or {}),
        "long": audit_view(audits.get(600) or {}),
        "held_out": selection.get("held_out") or {},
        "paired": selection.get("paired") or {},
        "rolling": selection.get("rolling_origin") or {},
    }


def audit_view(audit: Mapping[str, Any]) -> dict[str, Any]:
    equal = next((row for row in audit.get("sources") or [] if row.get("name") == "equal_blend"), {})
    reality = audit.get("reality_check") or {}
    return {
        "window": int(audit.get("window") or 0),
        "avg": float(equal.get("avg_hits") or 0.0),
        "lift": float(equal.get("mean_excess") or 0.0),
        "q": optional_float(equal.get("q_fdr"), 1.0),
        "reality_p": optional_float(reality.get("p_data_snooping"), 1.0),
    }


def weight_rows(weights: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"name": name.replace("_line", ""), "value": float(value)}
        for name, value in sorted(weights.items(), key=lambda item: -float(item[1]))
        if float(value) > 0
    ]


def number_cells(values: Any) -> list[dict[str, Any]]:
    return [{"value": f"{int(value):02d}", "hit": False} for value in values] if isinstance(values, list) else []


def optional_float(value: Any, default: float) -> float:
    return float(value) if value is not None else default


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
