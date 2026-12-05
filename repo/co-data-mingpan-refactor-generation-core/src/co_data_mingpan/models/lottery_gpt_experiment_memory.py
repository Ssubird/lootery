"""Experiment-memory adapter for LotteryGPT source-token conditioning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER


def load_experiment_memory_rankings(
    path: Path | str,
    *,
    top_k: int = 20,
) -> tuple[dict[str, tuple[tuple[int, ...], ...]], tuple[tuple[int, ...], ...], dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"experiment memory file does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError(f"experiment memory payload must be a mapping: {type(payload).__name__}")
    source_names = _source_names(payload)
    expected_count = len(source_names)
    historical_raw = payload.get("historical_rankings_by_period")
    if not isinstance(historical_raw, Mapping):
        raise KeyError("experiment memory requires historical_rankings_by_period mapping")
    historical = {
        str(period): _rankings(rankings, top_k=top_k, expected_count=expected_count, period=str(period))
        for period, rankings in historical_raw.items()
    }
    current = _rankings(
        payload.get("current_rankings", ()),
        top_k=top_k,
        expected_count=expected_count,
        period="current",
        allow_empty=True,
    )
    metadata = dict(payload.get("metadata", {})) if isinstance(payload.get("metadata", {}), Mapping) else {}
    metadata.update(
        {
            "experiment_memory_path": str(path),
            "source_names": source_names,
            "source_count": expected_count,
            "historical_period_count": len(historical),
            "current_source_count": len(current),
            "top_k": int(top_k),
        }
    )
    return historical, current, metadata


def _source_names(payload: Mapping[str, Any]) -> tuple[str, ...]:
    raw = payload.get("source_names")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise KeyError("experiment memory requires non-empty source_names list")
    names = tuple(str(item) for item in raw if str(item).strip())
    if not names:
        raise ValueError("experiment memory source_names cannot be empty")
    if len(set(names)) != len(names):
        raise ValueError(f"experiment memory source_names must be unique: {names}")
    return names


def _rankings(
    raw: Any,
    *,
    top_k: int,
    expected_count: int,
    period: str,
    allow_empty: bool = False,
) -> tuple[tuple[int, ...], ...]:
    if raw in (None, ()) and allow_empty:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TypeError(f"experiment memory rankings for {period} must be a sequence")
    rows = tuple(_ranking(item, top_k=top_k, period=period) for item in raw)
    if not rows and allow_empty:
        return ()
    if len(rows) != expected_count:
        raise ValueError(
            f"experiment memory rankings for {period} have {len(rows)} sources; expected {expected_count}"
        )
    return rows


def _ranking(raw: Any, *, top_k: int, period: str) -> tuple[int, ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise TypeError(f"experiment memory source ranking for {period} must be a sequence")
    values: list[int] = []
    seen: set[int] = set()
    for item in raw:
        number = int(item)
        if number < KENO8_MIN_NUMBER or number > KENO8_MAX_NUMBER:
            raise ValueError(f"experiment memory number out of range at {period}: {number}")
        if number not in seen:
            seen.add(number)
            values.append(number)
        if len(values) >= int(top_k):
            break
    if not values:
        raise ValueError(f"experiment memory source ranking for {period} is empty")
    return tuple(values)
