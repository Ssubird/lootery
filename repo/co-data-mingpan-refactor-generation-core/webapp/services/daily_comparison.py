"""Build settled-period recommendation versus draw comparisons."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from webapp.config import HISTORY_PATH, ROOT

ARCHIVE_DIR = ROOT / "reports" / "archive"
DEFAULT_LIMIT = 7


def build(limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    history = _history_by_period()
    rows = []
    for archive in _archives():
        period = archive.name
        actual = history.get(period)
        if not actual:
            continue
        daily = _read(archive / "daily_prediction_report.json")
        if not daily:
            continue
        rows.append(_period_row(archive, daily, actual))
        if len(rows) >= limit:
            break
    return {"exists": bool(rows), "rows": rows, "count": len(rows)}


def _period_row(archive: Path, daily: dict[str, Any], actual: list[int]) -> dict[str, Any]:
    columns = _daily_columns(daily, actual)
    live_gbm_rows = []
    shadow_rows = []
    live_gbm = _read(archive / "daily_forecast.json")
    main = (live_gbm.get("main") or (live_gbm.get("portfolio") or {}).get("main") or []) if live_gbm else []
    if isinstance(main, dict):
        main = [main]
    if main:
        live_gbm_rows.append(_recommendation("主#1", main[0].get("ticket"), actual))
    shadow = _read(archive / "shadow_evidence_report.json")
    flow = (shadow.get("current") or {}).get("user_flow") if shadow else None
    if flow:
        shadow_rows.append(_recommendation("母票6", flow.get("seed_ticket"), actual))
        shadow_rows.append(_recommendation("变形6", flow.get("transformed_ticket"), actual))
    columns.extend((live_gbm_rows, shadow_rows))
    return {
        "period": archive.name,
        "date": _date_for(daily),
        "actual": _cells(actual, actual),
        "actual_count": len(actual),
        "columns": columns,
    }


def _daily_columns(daily: dict[str, Any], actual: list[int]) -> list[list[dict[str, Any]]]:
    by_key: dict[str, list[dict[str, Any]]] = {key: [] for key in ("mingpan", "data", "fusion")}
    for line in daily.get("three_lines") or []:
        key = str(line.get("key") or "")
        if key in by_key:
            by_key[key].append(_recommendation("5球", line.get("pick5"), actual))
    residual = []
    for line in daily.get("experiment_lines") or []:
        ticket = (line.get("ticket") or {}).get("pick5")
        residual.append(_recommendation("5球", ticket, actual))
    return [by_key["mingpan"], by_key["data"], by_key["fusion"], residual]


def _recommendation(label: str, ticket: Any, actual: list[int]) -> dict[str, Any]:
    numbers = [int(value) for value in ticket or []]
    hits = sorted(set(numbers) & set(actual))
    return {
        "label": label,
        "ticket": _cells(numbers, hits),
        "hits": len(hits),
        "hit_numbers": [f"{number:02d}" for number in hits],
        "size": len(numbers),
    }


def _history_by_period() -> dict[str, list[int]]:
    payload = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    return {str(row["period"]): [int(value) for value in row.get("numbers") or []] for row in payload}


def _archives() -> list[Path]:
    if not ARCHIVE_DIR.exists():
        return []
    return sorted(
        (path for path in ARCHIVE_DIR.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
        reverse=True,
    )


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _date_for(daily: dict[str, Any]) -> str:
    return str((daily.get("target") or {}).get("date") or "")


def _cells(values: list[int], hits: list[int]) -> list[dict[str, Any]]:
    hit_set = set(hits)
    return [{"value": f"{number:02d}", "hit": number in hit_set} for number in values]
