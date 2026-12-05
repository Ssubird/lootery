"""Cold-number summaries for Keno8 analysis pages."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from webapp.config import ROOT

PREDICT_DATA = ROOT / "data" / "predict" / "keno8_predict_data.json"
NUMBER_RANGE = range(1, 81)
WINDOW_SIZE = 50
PICK_LIMIT = 5


def build(path: Path = PREDICT_DATA) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": _relative_path(path), "window": WINDOW_SIZE, "items": []}
    rows = _settled_rows(path)[-WINDOW_SIZE:]
    items = _cold_items(rows)
    return {
        "exists": bool(rows),
        "path": _relative_path(path),
        "window": len(rows),
        "requested_window": WINDOW_SIZE,
        "period_range": _period_range(rows),
        "items": items[:PICK_LIMIT],
    }


def _settled_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"cold50 source is not a list: {path}")
    return [row for row in payload if isinstance(row, dict) and row.get("numbers")]


def _cold_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = {number: 0 for number in NUMBER_RANGE}
    last_index: dict[int, int] = {}
    last_period: dict[int, str] = {}
    for index, row in enumerate(rows):
        period = str(row.get("period") or "")
        for number in _numbers(row):
            counts[number] += 1
            last_index[number] = index
            last_period[number] = period
    total = len(rows)
    ranked = sorted(
        NUMBER_RANGE,
        key=lambda number: (counts[number], -_gap(total, last_index.get(number)), number),
    )
    return [
        {
            "value": f"{number:02d}",
            "count": counts[number],
            "gap": _gap(total, last_index.get(number)),
            "last_period": last_period.get(number, ""),
        }
        for number in ranked
    ]


def _numbers(row: dict[str, Any]) -> list[int]:
    return [int(value) for value in row.get("numbers") or [] if 1 <= int(value) <= 80]


def _gap(total: int, index: int | None) -> int:
    if index is None:
        return total
    return total - index - 1


def _period_range(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    return [str(rows[0].get("period") or ""), str(rows[-1].get("period") or "")]


def _relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)
