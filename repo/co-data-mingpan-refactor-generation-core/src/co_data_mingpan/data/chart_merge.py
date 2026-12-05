"""Merge chart JSON inputs into prediction data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.data.json_io import read_json, write_json


@dataclass(frozen=True)
class MergeSummary:
    output_path: Path
    full_lite_count: int
    interim_count: int
    merged_history_count: int
    target_period: str
    first_period: str
    last_period: str


def merge_prediction_data(
    *,
    charts_lite_path: Path,
    interim_charts_path: Path,
    next_chart_path: Path,
    output_path: Path,
    history_limit: int | None = None,
) -> MergeSummary:
    lite_rows = load_chart_rows(charts_lite_path)
    # Interim charts are an optional legacy overlay. A clean native install can
    # merge its generated full charts and next chart without importing a sibling repo.
    interim_rows = load_chart_rows(interim_charts_path) if interim_charts_path.exists() else []
    history_rows = trim_history(merge_unique([*lite_rows, *interim_rows]), history_limit)
    next_chart = chart_to_lite(read_mapping(next_chart_path))
    write_json(output_path, [*history_rows, next_chart])
    return MergeSummary(
        output_path=output_path,
        full_lite_count=len(lite_rows),
        interim_count=len(interim_rows),
        merged_history_count=len(history_rows),
        target_period=str(next_chart["period"]),
        first_period=str(history_rows[0]["period"]) if history_rows else "",
        last_period=str(history_rows[-1]["period"]) if history_rows else "",
    )


def load_chart_rows(path: Path) -> list[dict[str, Any]]:
    rows = read_json(path)
    if not isinstance(rows, list):
        raise TypeError(f"chart rows must be a list: {path}")
    return [chart_to_lite(read_row(row, path)) for row in rows]


def read_mapping(path: Path) -> Mapping[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise TypeError(f"chart payload must be a mapping: {path}")
    return payload


def read_row(row: Any, path: Path) -> Mapping[str, Any]:
    if not isinstance(row, Mapping):
        raise TypeError(f"chart row must be a mapping in {path}: {row}")
    return row


def chart_to_lite(row: Mapping[str, Any]) -> dict[str, Any]:
    if "daily_energy" in row and "hourly_energy" in row:
        return normalize_lite_chart(row)
    return simplify_full_chart(row)


def normalize_lite_chart(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "period": str(required_value(row, "period")),
        "date": row.get("date"),
        "chineseDate": row.get("chineseDate"),
        "numbers": list(row.get("numbers") or []),
        "daily_energy": dict(row.get("daily_energy") or {}),
        "hourly_energy": dict(row.get("hourly_energy") or {}),
    }


def simplify_full_chart(row: Mapping[str, Any]) -> dict[str, Any]:
    horoscope = mapping_value(row, "horoscope")
    daily = mapping_value(horoscope, "daily")
    hourly = mapping_value(horoscope, "hourly")
    astrolabe = mapping_value(row, "astrolabe")
    source = mapping_value(row, "source")
    option = mapping_value(row, "option")
    return {
        "period": str(required_value(row, "period")),
        "date": row.get("date") or option.get("dateStr"),
        "chineseDate": row.get("chineseDate") or astrolabe.get("chineseDate"),
        "numbers": list(source.get("numbers") or row.get("numbers") or []),
        "daily_energy": energy_block(daily),
        "hourly_energy": energy_block(hourly),
    }


def energy_block(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "stem": row.get("stem") or row.get("heavenlyStem"),
        "branch": row.get("branch") or row.get("earthlyBranch"),
        "mutagen": list(row.get("mutagen") or []),
    }


def merge_unique(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by_period = {str(period_key(row)): row for row in rows}
    return sorted(by_period.values(), key=period_key)


def trim_history(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None or limit <= 0:
        return rows
    return rows[-limit:]


def period_key(row: Mapping[str, Any]) -> int:
    return int(str(required_value(row, "period")))


def mapping_value(row: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = row.get(key) or {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping in period {row.get('period')}")
    return value


def required_value(row: Mapping[str, Any], key: str) -> Any:
    value = row.get(key)
    if value is None or value == "":
        raise ValueError(f"missing {key} in row: {row}")
    return value
