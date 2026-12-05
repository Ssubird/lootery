"""Dashboard freshness card: is the model eating the latest data? (改造计划 A4 · B6)

Thin facade over ``webapp.services.freshness``: wires the four
``FreshnessProvider``s with config paths (A4-lazy-resolving the policy-row training
rows the same way live GBM forecast does), runs them in one pass under a single clock, and
flattens the result into the exact view-model the dashboard template consumes.

The 5-positional-boolean ``_severity`` is gone — cross-source severity now lives in
``freshness.aggregate`` over the ``{channel: Freshness}`` map (改造计划 B6).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from co_data_mingpan.artifact_pointer import resolve

from webapp.config import HISTORY_PATH, ROOT
from webapp.services import report_paths
from webapp.services.freshness import (
    CodexStage2Freshness,
    DailyFreshness,
    Freshness,
    FreshnessContext,
    FreshnessProvider,
    LegacyFreshness,
    LiveGbmFreshness,
    aggregate,
)

EXPERIMENTS_DIR = ROOT / "reports" / "experiments"
POINTER_DIR = EXPERIMENTS_DIR / "pointers"
LIVE_GBM_FORECAST = report_paths.LIVE_FORECAST_DIR / "live_forecast.json"
THREE_LINE_ARCHIVE = ROOT / "reports" / "local_inputs" / "keno8_mingpan12_data_line_fusion.json"
CODEX_STAGE2_DIR = ROOT / "reports" / "local_inputs" / "codex_stage2"
DAILY_REPORT_PATH = ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"


def _policy_rows_path() -> Path | None:
    """Resolve the verified policy artifact, or return None before the first publish."""
    if not (POINTER_DIR / "policy_rows.json").exists():
        return None
    pointer = resolve("policy_rows", pointer_dir=POINTER_DIR, root=ROOT)
    return pointer.resolved_path(root=ROOT)


def _providers() -> tuple[FreshnessProvider, ...]:
    """The four active prediction sources."""
    return (
        LiveGbmFreshness(LIVE_GBM_FORECAST, _policy_rows_path()),
        DailyFreshness(DAILY_REPORT_PATH),
        LegacyFreshness(THREE_LINE_ARCHIVE),
        CodexStage2Freshness(CODEX_STAGE2_DIR),
    )


def build(now_ts: float | None = None) -> dict[str, Any]:
    """Dashboard freshness view-model. ``now_ts`` is injectable for deterministic tests."""
    ctx = FreshnessContext(
        history_max=_history_max_period(),
        now_ts=now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp(),
    )
    by_channel = {p.channel: p.freshness(ctx) for p in _providers()}
    return _flatten(by_channel, ctx.history_max)


def _flatten(by_channel: Mapping[str, Freshness], history_max: str | None) -> dict[str, Any]:
    """Assemble the active freshness contract."""
    severity, reasons = aggregate(by_channel)
    s = by_channel["live_gbm"].facts
    d = by_channel["daily"].facts
    legacy = by_channel["legacy"].facts
    codex = by_channel["codex_stage2"].facts
    return {
        "history_max_period": history_max,
        "live_gbm_training_cutoff": s["training_cutoff"],
        "live_gbm_training_periods": s["training_periods"],
        "live_gbm_generated_at": s["generated_at"],
        "live_gbm_target_period": s["target_period"],
        "policy_rows_generated_at": s["policy_rows_generated_at"],
        "policy_rows_max_period": s["policy_rows_max_period"],
        "policy_rows_age_days": s["policy_rows_age_days"],
        "gap_periods": s["gap"],
        "three_line_latest_period": legacy["latest_period"],
        "three_line_age_days": legacy["age_days"],
        "three_line_gap_periods": legacy["validation_gap"],
        "three_line_current_stale": legacy["current_stale"],
        "three_line_validation_gap_periods": legacy["validation_gap"],
        "codex_stage2_max_age_days": codex["max_age_days"],
        "codex_stage2_stale": codex["stale"],
        "daily_three_lines_source": d["source"],
        "daily_three_lines_fallback_reason": d["fallback_reason"],
        "daily_three_lines_archive_lag_periods": d["archive_lag_periods"],
        "severity": severity,
        "severity_reasons": reasons,
    }


def _history_max_period() -> str | None:
    if not HISTORY_PATH.exists():
        return None
    try:
        history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    periods = [str(r.get("period") or r.get("term") or "") for r in history if r]
    periods = [p for p in periods if p]
    return max(periods) if periods else None
