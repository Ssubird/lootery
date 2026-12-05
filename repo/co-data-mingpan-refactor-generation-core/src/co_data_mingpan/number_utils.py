"""Number sequence normalization helpers."""

from __future__ import annotations

from typing import Any, Sequence


def unique_numbers(values: Sequence[Any]) -> tuple[int, ...]:
    seen: set[int] = set()
    result: list[int] = []
    for value in values:
        number = int(value)
        if number in seen:
            continue
        seen.add(number)
        result.append(number)
    return tuple(result)
