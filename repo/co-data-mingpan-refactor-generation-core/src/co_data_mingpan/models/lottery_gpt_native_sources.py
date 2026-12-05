"""Deterministic full-coverage data source rankings for LotteryGPT tokens."""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.models.dataset import row_numbers, settled_rows

ALL_NUMBERS = tuple(range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1))
DEFAULT_NATIVE_DATA_SOURCES = ("short_frequency", "medium_frequency", "omission", "repeat_neighbor")
SHORT_WINDOW = 12
MEDIUM_WINDOW = 36
LONG_WINDOW = 120
NEIGHBOR_RADIUS = 1


def parse_native_data_source_names(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return DEFAULT_NATIVE_DATA_SOURCES
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not names:
        raise ValueError("native data source names must not be empty")
    unknown = sorted(set(names) - set(_ranker_names()))
    if unknown:
        raise ValueError(f"unknown native data source names: {unknown}")
    return names


def native_data_rankings_by_period(
    rows: Sequence[Mapping[str, object]],
    source_names: Sequence[str] = DEFAULT_NATIVE_DATA_SOURCES,
    *,
    top_k: int = 20,
) -> dict[str, tuple[tuple[int, ...], ...]]:
    settled = settled_rows(rows)
    result: dict[str, tuple[tuple[int, ...], ...]] = {}
    for index in range(1, len(settled)):
        period = str(settled[index].get("period"))
        history = [row_numbers(row) for row in settled[:index]]
        result[period] = native_data_rankings(history, source_names, top_k=top_k)
    return result


def current_native_data_rankings(
    rows: Sequence[Mapping[str, object]],
    source_names: Sequence[str] = DEFAULT_NATIVE_DATA_SOURCES,
    *,
    top_k: int = 20,
) -> tuple[tuple[int, ...], ...]:
    history = [row_numbers(row) for row in settled_rows(rows)]
    return native_data_rankings(history, source_names, top_k=top_k)


def native_data_rankings(
    history: Sequence[Sequence[int]],
    source_names: Sequence[str] = DEFAULT_NATIVE_DATA_SOURCES,
    *,
    top_k: int = 20,
) -> tuple[tuple[int, ...], ...]:
    rankers = _rankers()
    rows = []
    for name in source_names:
        if name not in rankers:
            raise ValueError(f"unknown native data source name: {name}")
        rows.append(tuple(rankers[name](history)[: max(0, int(top_k))]))
    return tuple(rows)


def _rankers():
    return {
        "short_frequency": lambda history: frequency_ranking(history, SHORT_WINDOW),
        "medium_frequency": lambda history: frequency_ranking(history, MEDIUM_WINDOW),
        "long_frequency": lambda history: frequency_ranking(history, LONG_WINDOW),
        "omission": omission_ranking,
        "repeat_neighbor": repeat_neighbor_ranking,
    }


def _ranker_names() -> tuple[str, ...]:
    return tuple(_rankers().keys())


def frequency_ranking(history: Sequence[Sequence[int]], window: int) -> tuple[int, ...]:
    counts = Counter(number for draw in history[-max(1, int(window)) :] for number in draw)
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (-counts[number], number)))


def omission_ranking(history: Sequence[Sequence[int]]) -> tuple[int, ...]:
    gaps = {number: len(history) for number in ALL_NUMBERS}
    for age, draw in enumerate(reversed(history)):
        for number in draw:
            gaps[int(number)] = min(gaps[int(number)], age)
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (-gaps[number], number)))


def repeat_neighbor_ranking(history: Sequence[Sequence[int]]) -> tuple[int, ...]:
    if not history:
        return ALL_NUMBERS
    last = tuple(int(number) for number in history[-1])
    scores = {number: 0 for number in ALL_NUMBERS}
    for number in last:
        for neighbor in range(number - NEIGHBOR_RADIUS, number + NEIGHBOR_RADIUS + 1):
            if KENO8_MIN_NUMBER <= neighbor <= KENO8_MAX_NUMBER:
                scores[neighbor] += NEIGHBOR_RADIUS + 1 - abs(neighbor - number)
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (-scores[number], number)))
