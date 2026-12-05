"""Keno8 history downloader and strict merge logic."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

import pandas as pd

from co_data_mingpan.data.json_io import read_json, write_json


KENO8_HISTORY_URL = "https://data.17500.cn/kl8_asc.txt"
REQUEST_TIMEOUT_SECONDS = 30
KENO8_NUMBER_COUNT = 20
MIN_KENO8_LINE_PARTS = 22
ISSUE_INDEX = 0
DATE_INDEX = 1
FIRST_NUMBER_INDEX = 2


@dataclass(frozen=True)
class HistoryUpdateSummary:
    output_path: Path
    downloaded_count: int
    existing_count: int
    merged_count: int
    latest_period: str


def update_keno8_history(
    *,
    output_path: Path,
    force: bool = False,
    max_count: int | None = None,
    source_url: str = KENO8_HISTORY_URL,
) -> HistoryUpdateSummary:
    downloaded = parse_keno8_text(download_text(source_url))
    existing = [] if force or not output_path.exists() else load_existing(output_path)
    merged = merge_records(existing, downloaded)
    if max_count and max_count > 0:
        merged = merged[:max_count]
    write_json(output_path, merged)
    latest = str(merged[0]["period"]) if merged else ""
    return HistoryUpdateSummary(
        output_path=output_path,
        downloaded_count=len(downloaded),
        existing_count=len(existing),
        merged_count=len(merged),
        latest_period=latest,
    )


def download_text(source_url: str) -> str:
    try:
        return _fetch(source_url)
    except ConnectionError as exc:
        if source_url.startswith("https://"):
            fallback_url = "http://" + source_url[len("https://"):]
            try:
                return _fetch(fallback_url)
            except ConnectionError:
                pass
        raise exc


def _fetch(url: str) -> str:
    request = Request(url, headers={"User-Agent": "co-data-mingpan/0.1"})
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            encoding = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(encoding)
    except HTTPError:
        raise
    except URLError as exc:
        raise ConnectionError(f"failed to download Keno8 history from {url}: {exc.reason}") from exc


def parse_keno8_text(text: str) -> list[dict[str, Any]]:
    records = [record for line in text.splitlines() if (record := parse_line(line))]
    if not records:
        raise ValueError("downloaded Keno8 history contains no valid rows")
    return sort_records(records)


def parse_line(line: str) -> dict[str, Any] | None:
    parts = line.strip().split()
    if len(parts) < MIN_KENO8_LINE_PARTS:
        return None
    period = parts[ISSUE_INDEX].strip()
    if not period:
        return None
    date = pd.to_datetime(parts[DATE_INDEX], errors="coerce")
    if not isinstance(date, pd.Timestamp):
        raise ValueError(f"invalid Keno8 draw date for period {period}: {parts[DATE_INDEX]}")
    numbers = [int(value) for value in parts[FIRST_NUMBER_INDEX : FIRST_NUMBER_INDEX + KENO8_NUMBER_COUNT]]
    validate_numbers(period, numbers)
    timestamp = date.tz_localize(timezone.utc).isoformat() if date.tzinfo is None else date.isoformat()
    return {"period": period, "timestamp": timestamp, "numbers": numbers}


def validate_numbers(period: str, numbers: Sequence[int]) -> None:
    if len(numbers) != KENO8_NUMBER_COUNT:
        raise ValueError(f"period {period} has {len(numbers)} numbers, expected {KENO8_NUMBER_COUNT}")
    invalid = [number for number in numbers if number < 1 or number > 80]
    if invalid:
        raise ValueError(f"period {period} has out-of-range numbers: {invalid}")
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"period {period} has duplicate numbers: {numbers}")


def load_existing(path: Path) -> list[dict[str, Any]]:
    rows = read_json(path)
    if not isinstance(rows, list):
        raise TypeError(f"history must be a list: {path}")
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def merge_records(existing: Sequence[Mapping[str, Any]], downloaded: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for row in [*existing, *downloaded]:
        period = str(row.get("period") or "")
        if not period:
            continue
        next_row = dict(row)
        if period in merged:
            assert_same_record(period, merged[period], next_row)
        merged[period] = next_row
    return sort_records(list(merged.values()))


def assert_same_record(period: str, current: Mapping[str, Any], incoming: Mapping[str, Any]) -> None:
    current_identity = record_identity(current)
    incoming_identity = record_identity(incoming)
    mismatches = [
        key
        for key in ("date", "numbers")
        if current_identity.get(key) is not None
        and incoming_identity.get(key) is not None
        and current_identity[key] != incoming_identity[key]
    ]
    if mismatches:
        raise ValueError(f"history conflict at period {period}: fields={mismatches}")


def record_identity(row: Mapping[str, Any]) -> dict[str, Any]:
    date = normalized_date(row)
    numbers = row.get("numbers")
    return {
        "date": date,
        "numbers": [int(number) for number in numbers] if isinstance(numbers, list) else None,
    }


def normalized_date(row: Mapping[str, Any]) -> str | None:
    raw = row.get("timestamp") or row.get("date") or row.get("draw_date")
    if raw in (None, ""):
        return None
    date = pd.to_datetime(raw, errors="coerce")
    if not isinstance(date, pd.Timestamp):
        return None
    return date.strftime("%Y-%m-%d")


def sort_records(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return sorted([dict(row) for row in rows], key=lambda row: int(str(row["period"])), reverse=True)
