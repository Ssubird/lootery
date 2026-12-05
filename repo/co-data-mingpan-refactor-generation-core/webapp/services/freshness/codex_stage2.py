"""codex_stage2 reports freshness (改造计划 B6 · B8).

The 4 codex Stage2 JSONs the native data/fusion line depends on. ``enters_production
=False``: an upstream feature input, never a hero-ticket source.

B8 (owner decision): this machine has no ``../codex-lottery`` sibling repo, so codex is
NOT refreshed here and must NOT raise a stale WARNING. It emits NO severity reason — its
age is surfaced as a passive INFO fact only ("不在本机刷新")，never faking fresh and never
hiding it (G8). The ``stale`` fact is kept purely so the UI can word that info line.
"""
from __future__ import annotations

from pathlib import Path

from webapp.services.freshness.protocol import Freshness, FreshnessContext, age_days

# Newest codex_stage2 file older than this many days → flagged in the INFO line (not a warning, B8).
STALE_DAYS = 3.0


class CodexStage2Freshness:
    """Upstream feature input — never the production hero; info-only (B8)."""

    channel = "codex_stage2"
    enters_production = False

    def __init__(self, reports_dir: Path, stale_days: float = STALE_DAYS) -> None:
        self._reports_dir = reports_dir
        self._stale_days = stale_days

    def freshness(self, ctx: FreshnessContext) -> Freshness:
        max_age, min_age, count = _scan(self._reports_dir, ctx.now_ts)
        return Freshness(
            channel=self.channel,
            enters_production=self.enters_production,
            facts={
                "max_age_days": max_age,
                "min_age_days": min_age,
                "file_count": count,
                "stale": isinstance(max_age, (int, float)) and max_age > self._stale_days,
            },
            # B8: NO soft_reasons — codex never escalates severity on this machine.
        )


def _scan(reports_dir: Path, now_ts: float) -> tuple[float | None, float | None, int]:
    if not reports_dir.exists():
        return None, None, 0
    files = list(reports_dir.glob("*.json"))
    if not files:
        return None, None, 0
    ages = [age_days(now_ts, f.stat().st_mtime) for f in files]
    return max(ages), min(ages), len(files)
