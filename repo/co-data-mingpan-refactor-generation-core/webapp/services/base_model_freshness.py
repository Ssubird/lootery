"""Base-model freshness view model for web pages."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from webapp.services import model_freshness, model_state

BASE_MODEL_TIER = "T3"
LIVE_GBM_ARTIFACT_ID = "live_gbm_forecast"
STALE_AFTER_SECONDS = 30 * 24 * 60 * 60
SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 60 * SECONDS_PER_MINUTE
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR
BLOCKING_SEVERITIES = frozenset({"stale", "unknown"})


def build() -> dict[str, Any]:
    state = model_state.view()
    tier = (state.get("tiers") or {}).get(BASE_MODEL_TIER) or {}
    freshness = model_freshness.build()
    artifact_run_at = freshness.get("live_gbm_generated_at") or freshness.get("policy_rows_generated_at") or ""
    last_run_at = artifact_run_at or tier.get("last_run_at") or ""
    age_seconds = _age_seconds(last_run_at)
    artifact_status = _artifact_status(freshness)
    return {
        "tier": BASE_MODEL_TIER,
        "last_run_at": last_run_at,
        "last_status": artifact_status or tier.get("last_status") or "unknown",
        "last_artifact_id": _artifact_id(artifact_run_at, tier),
        "age_seconds": age_seconds,
        "age_label": _human_age(age_seconds),
        "stale": _is_stale(freshness, age_seconds),
        "source": "live_gbm_artifact" if artifact_run_at else "model_state",
        "history_max_period": freshness.get("history_max_period"),
        "live_gbm_training_cutoff": freshness.get("live_gbm_training_cutoff"),
        "live_gbm_target_period": freshness.get("live_gbm_target_period"),
        "policy_rows_max_period": freshness.get("policy_rows_max_period"),
        "gap_periods": freshness.get("gap_periods"),
        "severity": freshness.get("severity"),
    }


def _artifact_status(freshness: dict[str, Any]) -> str:
    if freshness.get("live_gbm_target_period") and freshness.get("policy_rows_max_period"):
        return "success" if freshness.get("severity") == "fresh" else str(freshness.get("severity") or "unknown")
    return ""


def _artifact_id(artifact_run_at: str, tier: dict[str, Any]) -> str:
    if artifact_run_at:
        return LIVE_GBM_ARTIFACT_ID
    return tier.get("last_artifact_id") or ""


def _is_stale(freshness: dict[str, Any], age_seconds: int | None) -> bool:
    severity = freshness.get("severity")
    if severity:
        return severity in BLOCKING_SEVERITIES
    return age_seconds is None or age_seconds > STALE_AFTER_SECONDS


def _age_seconds(iso_value: str) -> int | None:
    if not iso_value:
        return None
    try:
        parsed = datetime.fromisoformat(iso_value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    delta = datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)
    return max(0, int(delta.total_seconds()))


def _human_age(seconds: int | None) -> str:
    if seconds is None:
        return "从未更新"
    if seconds < SECONDS_PER_MINUTE:
        return f"{seconds} 秒前"
    if seconds < SECONDS_PER_HOUR:
        return f"{seconds // SECONDS_PER_MINUTE} 分钟前"
    if seconds < SECONDS_PER_DAY:
        return f"{seconds // SECONDS_PER_HOUR} 小时前"
    return f"{seconds // SECONDS_PER_DAY} 天前"
