"""Explicit single-draw history import."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from co_data_mingpan.data.history_update import load_existing, merge_records, validate_numbers
from co_data_mingpan.data.json_io import write_json


@dataclass(frozen=True)
class DrawImportSummary:
    output_path: Path
    period: str
    timestamp: str
    number_count: int
    merged_count: int
    latest_period: str


def import_keno8_draw(
    *,
    output_path: Path,
    period: str,
    date: str,
    numbers: Sequence[int],
) -> DrawImportSummary:
    record = build_record(period=period, date=date, numbers=numbers)
    existing = load_existing(output_path) if output_path.exists() else []
    merged = merge_records(existing, [record])
    write_json(output_path, merged)
    return DrawImportSummary(
        output_path=output_path,
        period=record["period"],
        timestamp=record["timestamp"],
        number_count=len(record["numbers"]),
        merged_count=len(merged),
        latest_period=str(merged[0]["period"]) if merged else "",
    )


def build_record(*, period: str, date: str, numbers: Sequence[int]) -> dict[str, Any]:
    normalized_period = period.strip()
    if not normalized_period.isdigit():
        raise ValueError(f"period must be numeric: {period}")
    parsed_numbers = tuple(int(number) for number in numbers)
    validate_numbers(normalized_period, parsed_numbers)
    return {
        "period": normalized_period,
        "timestamp": normalize_date(date),
        "numbers": list(parsed_numbers),
    }


def normalize_date(value: str) -> str:
    parsed = pd.to_datetime(value, errors="coerce")
    if not isinstance(parsed, pd.Timestamp):
        raise ValueError(f"invalid draw date: {value}")
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize(timezone.utc)
    return parsed.isoformat()
