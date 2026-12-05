"""Strict daily/residual source loading for the ticket-policy workflow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

TICKET_SIZE = 5
POOL_SIZE = 12


@dataclass(frozen=True)
class SourcePools:
    period: str
    date: str
    source: str
    fusion_pool12: tuple[int, ...]
    fusion_pick5: tuple[int, ...]
    mingpan_pool12: tuple[int, ...]
    data_pool12: tuple[int, ...]
    residual_pick5: tuple[int, ...]
    residual_pool12: tuple[int, ...]


def load_archived_pools(archive_root: Path, period: str) -> SourcePools:
    archive_dir = archive_root / period
    daily = _read_json(archive_dir / "daily_prediction_report.json")
    residual = _read_json(archive_dir / "residual_attention_model.json")
    return source_pools(daily, residual, str(archive_dir))


def load_current_pools(latest_daily: Path, latest_residual: Path) -> SourcePools:
    return source_pools(_read_json(latest_daily), _read_json(latest_residual), str(latest_daily))


def source_pools(
    daily: Mapping[str, Any],
    residual: Mapping[str, Any],
    source: str,
) -> SourcePools:
    target = daily.get("target") or {}
    residual_current = residual.get("current") or {}
    period = str(target.get("period") or "")
    residual_period = str(residual_current.get("target_period") or "")
    if residual_period and residual_period != period:
        raise ValueError(f"residual target mismatch: {residual_period} != {period}")
    fusion = line_by_key(daily, "fusion")
    mingpan = line_by_key(daily, "mingpan")
    data = line_by_key(daily, "data")
    return SourcePools(
        period=period,
        date=str(target.get("date") or ""),
        source=source,
        fusion_pool12=_pool(fusion.get("pool12"), "fusion pool12"),
        fusion_pick5=_ticket(fusion.get("pick5"), "fusion pick5"),
        mingpan_pool12=_pool(mingpan.get("pool12"), "mingpan pool12"),
        data_pool12=_pool(data.get("pool12"), "data pool12"),
        residual_pick5=_ticket(residual_current.get("pick5"), "residual pick5"),
        residual_pool12=_pool(residual_current.get("pool12"), "residual pool12"),
    )


def line_by_key(daily: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    for line in daily.get("three_lines") or []:
        if line.get("key") == key:
            return line
    raise ValueError(f"daily report missing line: {key}")


def _pool(values: Any, label: str) -> tuple[int, ...]:
    numbers = _numbers(values, label)
    if len(numbers) < POOL_SIZE:
        raise ValueError(f"{label} needs at least {POOL_SIZE} numbers, got {len(numbers)}")
    return numbers[:POOL_SIZE]


def _ticket(values: Any, label: str) -> tuple[int, ...]:
    numbers = _numbers(values, label)
    if len(numbers) != TICKET_SIZE:
        raise ValueError(f"{label} needs {TICKET_SIZE} numbers, got {len(numbers)}")
    return numbers


def _numbers(values: Any, label: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{label} must be a sequence")
    numbers = tuple(int(value) for value in values)
    if len(set(numbers)) != len(numbers) or any(number < 1 or number > 80 for number in numbers):
        raise ValueError(f"{label} contains invalid numbers: {numbers}")
    return numbers


def _read_json(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise TypeError(f"report must be a JSON object: {path}")
    return payload
