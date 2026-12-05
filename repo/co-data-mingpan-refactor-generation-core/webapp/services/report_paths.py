"""Single source of truth for report file paths (改造计划 A5).

Removes the vXX directory literals that were duplicated across
analysis_overview / model_freshness /
overview services and the worker. Two kinds of path live here:

``promoted_report(channel, key)`` — versioned, read-only experiment reports
    (stage36/37/38/39/40/27/29/43/44/55). Resolved through the artifact
    **registry** (``registry.get_promoted``), the project's existing single source
    of truth for "which artifact is promoted to a channel". Returns ``None`` —
    explicitly, never a silent fallback (诚实红线 G8) — when the channel has no
    promoted artifact or the key is absent, so callers render an honest
    "missing report" state instead of reading a guessed path.

Stable production output dirs (``LIVE_FORECAST_DIR`` / ``STAGE51_LATEST_DIR`` /
    production report directories — fixed locations the worker
    WRITES live results to. These are write-targets, not promoted artifacts, so
    they are named constants defined **once** here rather than registry
    promotions: the worker imports them to write, the overview services import
    them to read. (Training-input dirs like ``v57b_*`` are NOT here — those rotate
    by mtime and are lazy-resolved via ``co_data_mingpan.artifact_paths``, 改造计划 A4.)

Relative registry paths are resolved against ``ROOT`` (portable); absolute paths
(legacy machine-specific entries) are returned unchanged.
"""
from __future__ import annotations

from pathlib import Path

from co_data_mingpan import registry

from webapp.config import EXPERIMENTS_DIR, ROOT

# Stable production output dirs — worker writes, overview services read.
LIVE_FORECAST_DIR = EXPERIMENTS_DIR / "live_forecast"
STAGE51_LATEST_DIR = EXPERIMENTS_DIR / "v86_stage51_buy_strategy_model_latest"
STAGE50_SWEEP_DIR = EXPERIMENTS_DIR / "v79_buy_strategy_sweep_20260521"

_STAGE51_DATED_GLOB = "v86_stage51_buy_strategy_model_2*"


def _resolve(path_str: str) -> Path:
    """Make a registry path absolute: ROOT-join relatives, keep absolutes as-is."""
    path = Path(path_str)
    return path if path.is_absolute() else (ROOT / path)


def promoted_report(channel: str, key: str = "report") -> Path | None:
    """Filesystem path of the promoted artifact for ``channel``/``key``, else None.

    ``None`` means "no promoted artifact on this channel" or "that key is absent
    from its ``paths``" — surfaced explicitly so the caller shows a missing-report
    state; never a fabricated or guessed path (G8).
    """
    artifact = registry.get_promoted(channel)
    if artifact is None:
        return None
    path_str = artifact.paths.get(key)
    if not path_str:
        return None
    return _resolve(path_str)


def stage51_dir() -> Path:
    """Resolve the Stage51 buy-strategy-model dir: prefer the rolling ``_latest``
    (refreshed by ``worker._post_buy_strategy``), else the newest dated dir."""
    if STAGE51_LATEST_DIR.exists():
        return STAGE51_LATEST_DIR
    dated = sorted(EXPERIMENTS_DIR.glob(_STAGE51_DATED_GLOB), reverse=True)
    return dated[0] if dated else STAGE51_LATEST_DIR
