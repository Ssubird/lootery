"""Small analysis-page view model for the active DBSCAN negative pool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from co_data_mingpan.sources.negative_pool import (
    DEFAULT_HISTORY_PATH,
    NEGATIVE_GATE_STATS,
    actual_for_period,
    compute_from_live,
)
from webapp.config import ROOT

ARCHIVE_ROOT = ROOT / "reports" / "archive"


def build(target_period: str | None = None) -> dict[str, Any]:
    latest = _latest_live_forecast(target_period)
    if latest is None:
        return {"exists": False, "negative_gate_stats": NEGATIVE_GATE_STATS, "current_overlay": None}
    try:
        period, pool = compute_from_live(latest)
    except FileNotFoundError as exc:
        return {
            "exists": False,
            "negative_gate_stats": NEGATIVE_GATE_STATS,
            "current_overlay": None,
            "unavailable_reason": str(exc),
        }
    if target_period is not None and period != str(target_period):
        return {"exists": False, "negative_gate_stats": NEGATIVE_GATE_STATS, "current_overlay": None}
    actual = actual_for_period(DEFAULT_HISTORY_PATH, period)
    actual_set = set(actual or ())
    return {
        "exists": True,
        "negative_gate_stats": NEGATIVE_GATE_STATS,
        "current_overlay": {
            "target_period": period,
            "negative_pool": list(pool),
            "target_period_drawn": actual is not None,
            "negative_gate_hits_in_actual": sum(number in actual_set for number in pool) if actual is not None else None,
        },
    }


def _latest_live_forecast(target_period: str | None = None) -> Path | None:
    if target_period is None or not target_period or not ARCHIVE_ROOT.exists():
        return None
    candidate = ARCHIVE_ROOT / str(target_period) / "live_forecast.json"
    return candidate if candidate.is_file() else None
