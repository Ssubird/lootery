"""Live GBM hero evidence view model.

Reads the archived pre-draw forecasts, keeps only the settled periods that
recorded the rules fingerprint currently in force, and runs the shared
``evidence_gate`` over them. Forecasts archived before artifacts carried a
fingerprint are reported as unattributed rather than credited to today's rules.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from co_data_mingpan.evaluation.live_gbm_evidence import (
    HeroSettlement,
    build_hero_evidence,
    hero_rules_fingerprint,
)

from webapp.config import ROOT

ARCHIVE_ROOT = ROOT / "reports" / "archive"
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
FORECAST_NAME = "daily_forecast.json"
LIVE_GBM_SOURCE = "live_gbm_forecast"
RULES_FROZEN_AT = "generation-core: hero gated on evidence_gate"


def build() -> dict[str, Any]:
    fingerprint = hero_rules_fingerprint()
    settlements = _archived_settlements(_actual_by_period())
    evidence = build_hero_evidence(settlements, fingerprint, RULES_FROZEN_AT)
    payload = evidence.payload()
    return {
        **payload,
        "settled_periods_total": len(settlements),
        "observed_mean_hits": payload["metrics"]["observed_mean"],
        "matched_expected_hits": payload["metrics"]["matched_expected_mean"],
    }


def _actual_by_period() -> dict[str, set[int]]:
    if not HISTORY_PATH.exists():
        return {}
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    return {str(row["period"]): {int(n) for n in row["numbers"]} for row in rows}


def _archived_settlements(actual_by_period: dict[str, set[int]]) -> tuple[HeroSettlement, ...]:
    return tuple(
        settlement
        for directory in sorted(ARCHIVE_ROOT.glob("*/"))
        for settlement in _settlement(directory / FORECAST_NAME, actual_by_period)
    )


def _settlement(
    path: Path,
    actual_by_period: dict[str, set[int]],
) -> tuple[HeroSettlement, ...]:
    forecast = _forecast(path)
    period = str(forecast.get("period") or "")
    ticket = _hero_ticket(forecast)
    if forecast.get("source") != LIVE_GBM_SOURCE or not ticket or period not in actual_by_period:
        return ()
    return (
        HeroSettlement(
            period=period,
            ticket=ticket,
            actual=tuple(sorted(actual_by_period[period])),
            rules_fingerprint=str(forecast.get("rules_fingerprint") or ""),
        ),
    )


def _forecast(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _hero_ticket(forecast: dict[str, Any]) -> tuple[int, ...]:
    main = forecast.get("main")
    numbers = main.get("ticket") if isinstance(main, dict) else main
    if not isinstance(numbers, list):
        return ()
    return tuple(int(number) for number in numbers)
