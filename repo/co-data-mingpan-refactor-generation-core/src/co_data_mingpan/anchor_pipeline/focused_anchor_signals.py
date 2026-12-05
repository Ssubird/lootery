"""Source-anchor signal adapter used by the focused anchor selector."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.anchor_pipeline.anchor_features import inside

SIGNAL_VARIANTS = {
    "upstream_anchor_rows": "source_anchor_upstream",
    "root_anchor_cold50": "source_anchor_cold",
    "root_anchor_neighbor": "source_anchor_neighbor",
}


@dataclass(frozen=True)
class SourceAnchorSignals:
    source: str
    current_period: str
    historical: Mapping[str, Mapping[str, tuple[int, ...]]]
    current: Mapping[str, tuple[int, ...]]


def load(path: Path) -> SourceAnchorSignals:
    payload = json.loads(path.read_text(encoding="utf-8"))
    historical: dict[str, dict[str, tuple[int, ...]]] = {}
    for row in payload.get("rows") or []:
        variant = str(row.get("variant") or "")
        if variant not in SIGNAL_VARIANTS:
            continue
        target = str(row.get("target") or "")
        _add_historical(historical, target, variant, _ticket(row.get("main1_ticket") or [], f"{target}:{variant}"))
    current_raw = payload.get("current") or {}
    current = {
        variant: _ticket((current_raw.get(variant) or {}).get("main1") or [], f"current:{variant}")
        for variant in SIGNAL_VARIANTS
    }
    return SourceAnchorSignals(str(path), str(current_raw.get("target") or ""), historical, current)


def _add_historical(
    historical: dict[str, dict[str, tuple[int, ...]]],
    target: str,
    variant: str,
    ticket: tuple[int, ...],
) -> None:
    period_map = historical.setdefault(target, {})
    existing = period_map.get(variant)
    if existing is not None and existing != ticket:
        raise ValueError(f"conflicting source-anchor signal target={target} variant={variant}")
    period_map[variant] = ticket


def _ticket(values: Sequence[Any], label: str) -> tuple[int, ...]:
    ticket = tuple(int(number) for number in values)
    if len(ticket) != 5 or len(set(ticket)) != 5 or any(not inside(number) for number in ticket):
        raise ValueError(f"invalid source-anchor ticket {label}: {values}")
    return ticket
