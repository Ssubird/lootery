"""Small pure functions shared by the ticket-policy orchestration."""

from __future__ import annotations

import statistics
from typing import Any, Sequence


def normalize_ticket(values: Any, size: int, label: str) -> tuple[int, ...]:
    ticket = normalize_numbers(values, label)
    if len(ticket) != size:
        raise ValueError(f"{label} needs {size} numbers, got {len(ticket)}")
    return ticket


def normalize_numbers(values: Any, label: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{label} must be a sequence")
    output = tuple(int(value) for value in values)
    if len(set(output)) != len(output) or any(number < 1 or number > 80 for number in output):
        raise ValueError(f"{label} contains invalid numbers: {output}")
    return output


def anchor_band(anchors: Sequence[int]) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                value
                for number in anchors
                for value in (number - 1, number, number + 1)
                if 1 <= value <= 80
            }
        )
    )


def hit_count(ticket: Sequence[int], actual: set[int]) -> int:
    return len(set(ticket) & actual)


def anchor_region_hits(anchors: Sequence[int], actual: set[int]) -> int:
    return sum(bool(set(anchor_band((number,))) & actual) for number in anchors)


def avg(values: Sequence[int]) -> float:
    return round(statistics.mean(values), 6) if values else 0.0


def copy_text(values: Sequence[int]) -> str:
    return "-".join(f"{int(number):02d}" for number in values)
