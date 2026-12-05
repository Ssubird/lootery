"""Daily report freshness (改造计划 B6).

Tracks the daily prediction report's three-line provenance — whether ``three_lines``
came from the legacy ``archive`` or fell back to the in-repo ``native`` path. Carries
no own stale reason: its archive-consumption flag only matters in combination with the
legacy archive's staleness, which is the cross-source rule in ``aggregate.py``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from webapp.services.freshness.protocol import Freshness, FreshnessContext


class DailyFreshness:
    """Production daily-pipeline output — enters_production True."""

    channel = "daily"
    enters_production = True

    def __init__(self, report_path: Path) -> None:
        self._report_path = report_path

    def freshness(self, ctx: FreshnessContext) -> Freshness:
        _ = ctx
        return Freshness(
            channel=self.channel,
            enters_production=self.enters_production,
            facts=_read(self._report_path),
        )


def _read(path: Path) -> dict[str, Any]:
    base: dict[str, Any] = {"source": None, "fallback_reason": None, "archive_lag_periods": None}
    if not path.exists():
        return base
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return base
    return {
        "source": data.get("three_lines_source"),
        "fallback_reason": data.get("three_lines_fallback_reason"),
        "archive_lag_periods": data.get("three_lines_archive_lag_periods"),
    }
