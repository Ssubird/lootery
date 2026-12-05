"""Track the model lifecycle state shown by the web console.

Persisted to data/runtime/model_state.json. Read/updated by:
- Worker after each retrain task finishes (T1/T2/T3)
- Webapp /model page for display

Tiers:
  T1 (seconds): per-prediction inference / calibration / portfolio selection
  T2 (minutes): ticket verifier refit (hourly or on user trigger)
  T3 (monthly): Stage33b/35 backbone health + residual evaluation
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Mapping

from webapp.config import MODEL_STATE, ensure_runtime_dirs

TIERS = ("T1", "T2", "T3")
TIER_DESCRIPTIONS = {
    "T1": "实时推理 / 每期校准 + 组合决策（秒级）",
    "T2": "验票器重训（分钟级，可手动触发）",
    "T3": "Backbone health + residual（手动）",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _empty_state() -> dict[str, Any]:
    return {
        "tiers": {
            tier: {
                "last_run_at": None,
                "last_artifact_id": None,
                "last_status": None,
                "description": TIER_DESCRIPTIONS[tier],
            }
            for tier in TIERS
        },
        "updated_at": None,
    }


def load() -> dict[str, Any]:
    ensure_runtime_dirs()
    if not MODEL_STATE.exists():
        return _empty_state()
    try:
        data = json.loads(MODEL_STATE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return _empty_state()
    base = _empty_state()
    if isinstance(data, dict) and "tiers" in data:
        for tier in TIERS:
            if tier in data.get("tiers", {}):
                base["tiers"][tier].update(data["tiers"][tier])
        base["updated_at"] = data.get("updated_at")
    return base


def record(
    tier: str,
    *,
    status: str,
    artifact_id: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Update the last-run record for a tier (called by worker)."""
    if tier not in TIERS:
        raise ValueError(f"tier must be in {TIERS}, got {tier!r}")
    state = load()
    state["tiers"][tier] = {
        "last_run_at": _utc_now_iso(),
        "last_artifact_id": artifact_id,
        "last_status": status,
        "note": note,
        "description": TIER_DESCRIPTIONS[tier],
    }
    state["updated_at"] = _utc_now_iso()
    ensure_runtime_dirs()
    MODEL_STATE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return state


def view() -> dict[str, Any]:
    """Read-only snapshot for /model page."""
    return load()
