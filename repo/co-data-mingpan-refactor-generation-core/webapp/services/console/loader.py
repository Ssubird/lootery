"""Report file loading shared by every console overview (改造计划 C1).

Splits the report-IO boundary out of the old console_overview god module: every
page-level overview asks ``load_reports()`` for the same ``{name: ReportLoad}`` map and
renders ``missing_reports()`` honestly when a promoted artifact is absent. Versioned
reports resolve through the artifact registry (改造计划 A5, via ``report_paths``);
stable production dir. A corrupt report propagates its
JSON error (G8 — never a silent empty payload); a missing one yields ``exists=False``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from webapp.config import ROOT
from webapp.services import report_paths

DAILY_REPORT  = ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"
LIVE_FORECAST = ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json"


@dataclass(frozen=True)
class ReportLoad:
    path: Path | None
    exists: bool
    payload: Any


def load_reports() -> dict[str, ReportLoad]:
    paths: dict[str, Path | None] = {
        "daily": DAILY_REPORT,
        "live_forecast": LIVE_FORECAST,
        "daily_forecast": report_paths.LIVE_FORECAST_DIR / "daily_forecast.json",
        "live_gbm_forecast": report_paths.LIVE_FORECAST_DIR / "live_forecast.json",
        "verifier": report_paths.promoted_report("verifier_report"),
        "production_decision": report_paths.promoted_report("daily_decision"),
        "pattern_mining": report_paths.promoted_report("pattern_mining"),
        "cadence": report_paths.promoted_report("cadence_report"),
        "calibration": report_paths.promoted_report("calibration"),
        "regime_detector": report_paths.promoted_report("regime_detector"),
        "set_ticket_metrics": report_paths.promoted_report("set_ticket_metrics"),
        "hit5_coverage": report_paths.promoted_report("hit5_coverage"),
        "short_term_reversion": report_paths.promoted_report("short_term_reversion"),
    }
    return {name: _read_report(path) for name, path in paths.items()}


def _read_report(path: Path | None) -> ReportLoad:
    if path is None or not path.exists():
        return ReportLoad(path=path, exists=False, payload=None)
    return ReportLoad(path=path, exists=True, payload=json.loads(path.read_text(encoding="utf-8")))


def missing_reports(reports: dict[str, ReportLoad]) -> list[dict[str, str]]:
    return [
        {"name": name, "path": str(rl.path)}
        for name, rl in reports.items()
        if not rl.exists
    ]
