"""Legacy three-line archive freshness (改造计划 B6 / G6).

The legacy ``命盘``/三线 fusion archive. ``enters_production=False``: 命盘 is a
comparison-only source and must never become the production hero (G6). Its mtime-age
and validation-scope gap only escalate to a hard stale reason WHEN the daily report is
still consuming this archive — that coupling is the cross rule in ``aggregate.py``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from webapp.services.freshness.protocol import Freshness, FreshnessContext, age_days, period_gap

# Archive file older than this many days, while daily still consumes it, is stale.
CURRENT_STALE_DAYS = 2.0
_MIN_SCOPE_LEN = 3


class LegacyFreshness:
    """Comparison-only 命盘 source — never the production hero (G6)."""

    channel = "legacy"
    enters_production = False

    def __init__(self, archive_path: Path, stale_days: float = CURRENT_STALE_DAYS) -> None:
        self._archive_path = archive_path
        self._stale_days = stale_days

    def freshness(self, ctx: FreshnessContext) -> Freshness:
        latest, aged = _read(self._archive_path, ctx.now_ts)
        current_stale = isinstance(aged, (int, float)) and aged > self._stale_days
        return Freshness(
            channel=self.channel,
            enters_production=self.enters_production,
            facts={
                "latest_period": latest,
                "age_days": aged,
                "validation_gap": period_gap(ctx.history_max, latest),
                "current_stale": bool(current_stale),
            },
        )


def _read(path: Path, now_ts: float) -> tuple[str | None, float | None]:
    if not path.exists():
        return None, None
    try:
        mtime = path.stat().st_mtime
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None, None
    return _latest_scope_period(data.get("scope")), age_days(now_ts, mtime)


def _latest_scope_period(scope: Any) -> str | None:
    if isinstance(scope, list) and len(scope) >= _MIN_SCOPE_LEN:
        return str(scope[-1])
    if isinstance(scope, dict):
        inner = scope.get("scope")
        if isinstance(inner, list) and inner:
            return str(inner[-1])
    return None
