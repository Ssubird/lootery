"""Strict reconciliation reader for current and legacy live GBM archives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

from co_data_mingpan.artifact_generation import validate_published_generation
from co_data_mingpan.evaluation.roi import PAYOUT_TABLES

FORECAST_GENERATION_FILES = ("daily_forecast.json", "live_forecast.json")


class LiveGbmArchive(NamedTuple):
    daily: dict[str, Any]
    live: dict[str, Any]
    artifact_schema: str
    source_artifact: str


def reconcile_live_gbm_forecast(
    archive_period: Path,
    actual: set[int],
    expected_period: str | None = None,
) -> dict[str, Any]:
    archived = _load_archive(archive_period)
    if archived is None:
        return {
            "available": False,
            "reason": "live_gbm_forecast_artifact_missing",
        }
    target_period = str(
        archived.live.get("target_period")
        or archived.daily.get("period")
        or ""
    )
    expected = str(expected_period or archive_period.name)
    _validate_target(archived, target_period, expected)
    rows = _forecast_rows(archived)
    return {
        "available": True,
        "target_period": target_period,
        "main": [_score_row(row, actual) for row in rows["main"]],
        "exploration": [_score_row(row, actual) for row in rows["exploration"]],
        "abstain": bool(archived.daily.get("abstain")),
        "abstain_reason": archived.daily.get("abstain_reason"),
        "generation_id": archived.live.get("generation_id"),
        "artifact_schema": archived.artifact_schema,
        "source_artifact": archived.source_artifact,
    }


def _load_archive(archive_period: Path) -> LiveGbmArchive | None:
    daily_path = archive_period / "daily_forecast.json"
    live_path = archive_period / "live_forecast.json"
    marker_path = archive_period / "generation.json"
    live = _read_json(live_path) if live_path.exists() else {}
    current_generation = bool(
        daily_path.exists()
        or marker_path.exists()
        or live.get("target_period")
        or live.get("portfolio")
    )
    if current_generation:
        validate_published_generation(archive_period, FORECAST_GENERATION_FILES)
        return LiveGbmArchive(
            daily=_read_json(daily_path),
            live=live,
            artifact_schema="live_gbm_forecast_v1",
            source_artifact="live_forecast.json",
        )
    legacy_path = archive_period / "stage52_decision.json"
    if not legacy_path.exists():
        return None
    legacy = _read_json(legacy_path)
    return LiveGbmArchive(
        daily={"period": legacy.get("target_period")},
        live=legacy,
        artifact_schema="legacy_stage52_v0",
        source_artifact="stage52_decision.json",
    )


def _validate_target(
    archived: LiveGbmArchive,
    target_period: str,
    expected_period: str,
) -> None:
    if not target_period:
        raise ValueError(f"{archived.source_artifact}: target period is required")
    if target_period != expected_period:
        raise ValueError(
            f"{archived.source_artifact}: target period mismatch: "
            f"expected={expected_period}, actual={target_period}"
        )


def _forecast_rows(archived: LiveGbmArchive) -> dict[str, list[dict[str, Any]]]:
    if archived.artifact_schema == "live_gbm_forecast_v1":
        main = archived.daily.get("main") or []
        return {
            "main": main if isinstance(main, list) else [main],
            "exploration": list(archived.daily.get("exploration") or []),
        }
    portfolio = archived.live.get("portfolio") or {}
    return {
        "main": list(portfolio.get("main") or []),
        "exploration": list(portfolio.get("exploration") or []),
    }


def _score_row(row: dict[str, Any], actual: set[int]) -> dict[str, Any]:
    ticket = list(row.get("ticket") or [])
    hits = sum(1 for number in ticket if number in actual)
    return {
        "ticket": ticket,
        "hits": hits,
        "verifier_score": row.get("verifier_score"),
        "source_layer": row.get("source_layer"),
        "xuan5_prize_per_unit": float(PAYOUT_TABLES.get("xuan5", {}).get(hits, 0.0)),
    }


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON object required: {path}")
    return data
