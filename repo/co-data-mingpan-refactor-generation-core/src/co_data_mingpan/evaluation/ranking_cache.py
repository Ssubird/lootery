"""JSON cache contract for reusable walk-forward ranking candidates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent

CACHE_VERSION = 1


@dataclass(frozen=True)
class RankingCandidateCache:
    events_by_name: dict[str, tuple[RankingEvent, ...]]
    current_by_name: dict[str, tuple[int, ...]]
    metadata: Mapping[str, Any]


def write_ranking_candidate_cache(
    path: Path,
    events_by_name: Mapping[str, Sequence[RankingEvent]],
    current_by_name: Mapping[str, Sequence[int]],
    metadata: Mapping[str, Any],
) -> None:
    payload = {
        "version": CACHE_VERSION,
        "metadata": dict(metadata),
        "events_by_name": {
            name: [_event_payload(event) for event in events]
            for name, events in sorted(events_by_name.items())
        },
        "current_by_name": {
            name: [int(number) for number in ranking]
            for name, ranking in sorted(current_by_name.items())
        },
    }
    write_json(path, payload)


def read_ranking_candidate_cache(path: Path) -> RankingCandidateCache:
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise TypeError(f"ranking candidate cache must be a mapping: {path}")
    if payload.get("version") != CACHE_VERSION:
        raise ValueError(f"unsupported ranking candidate cache version: {payload.get('version')!r}")
    raw_events = payload.get("events_by_name")
    raw_current = payload.get("current_by_name")
    if not isinstance(raw_events, Mapping) or not isinstance(raw_current, Mapping):
        raise ValueError(f"ranking candidate cache is incomplete: {path}")
    return RankingCandidateCache(
        events_by_name={name: tuple(_event_from_payload(row) for row in rows) for name, rows in raw_events.items()},
        current_by_name={name: tuple(int(number) for number in ranking) for name, ranking in raw_current.items()},
        metadata=dict(payload.get("metadata") or {}),
    )


def _event_payload(event: RankingEvent) -> dict[str, Any]:
    return {
        "period": str(event.period),
        "model": str(event.model),
        "ranked": [int(number) for number in event.ranked],
        "actual": sorted(int(number) for number in event.actual),
    }


def _event_from_payload(payload: Mapping[str, Any]) -> RankingEvent:
    return RankingEvent(
        period=str(payload["period"]),
        model=str(payload["model"]),
        ranked=tuple(int(number) for number in payload["ranked"]),
        actual=frozenset(int(number) for number in payload["actual"]),
    )
