"""Live GBM production source freshness."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from webapp.services.freshness.protocol import (
    SLIGHTLY_STALE_PERIOD_GAP,
    Freshness,
    FreshnessContext,
    age_days,
    period_gap,
)


class LiveGbmFreshness:
    """Production hero source — enters_production True."""

    channel = "live_gbm"
    enters_production = True

    def __init__(self, decision_path: Path, policy_rows_path: Path | None) -> None:
        self._decision_path = decision_path
        self._policy_rows_path = policy_rows_path

    def freshness(self, ctx: FreshnessContext) -> Freshness:
        decision = _read_decision(self._decision_path)
        policy_rows = _read_policy_rows(self._policy_rows_path, ctx.now_ts)
        gap = period_gap(ctx.history_max, decision["training_cutoff"])
        return Freshness(
            channel=self.channel,
            enters_production=self.enters_production,
            facts={**decision, **policy_rows, "gap": gap},
            stale_reasons=(f"live_gbm_training_gap_{gap}",)
            if gap is not None and gap > SLIGHTLY_STALE_PERIOD_GAP
            else (),
            soft_reasons=(f"live_gbm_training_gap_{gap}",)
            if gap is not None and 0 < gap <= SLIGHTLY_STALE_PERIOD_GAP
            else (),
        )


def _read_decision(path: Path) -> dict[str, Any]:
    base: dict[str, Any] = {
        "training_periods": None,
        "training_cutoff": None,
        "generated_at": None,
        "target_period": None,
    }
    if not path.exists():
        return base
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return base
    periods = data.get("training_periods")
    cutoff = str(periods[-1]) if isinstance(periods, list) and periods else None
    return {
        "training_periods": periods,
        "training_cutoff": cutoff,
        "generated_at": data.get("generated_at"),
        "target_period": str(data.get("target_period") or ""),
    }


def _read_policy_rows(path: Path | None, now_ts: float) -> dict[str, Any]:
    base: dict[str, Any] = {
        "policy_rows_generated_at": None,
        "policy_rows_max_period": None,
        "policy_rows_age_days": None,
    }
    if path is None or not path.exists():
        return base
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return base
    generated_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(timespec="seconds")
    aged = age_days(now_ts, mtime)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"policy_rows_generated_at": generated_at, "policy_rows_max_period": None, "policy_rows_age_days": aged}
    rows = data if isinstance(data, list) else data.get("rows") or []
    periods = [
        str(r.get("period") or r.get("target_period"))
        for r in rows
        if isinstance(r, dict) and (r.get("period") or r.get("target_period")) is not None
    ]
    return {
        "policy_rows_generated_at": generated_at,
        "policy_rows_max_period": max(periods) if periods else None,
        "policy_rows_age_days": aged,
    }
