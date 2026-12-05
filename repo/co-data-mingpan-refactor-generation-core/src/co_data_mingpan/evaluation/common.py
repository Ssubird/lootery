"""Small shared evaluation math helpers."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence


def max_drawdown_from_returns(values: Iterable[float], *, digits: int = 4) -> float:
    equity = 0.0
    peak = 0.0
    worst = 0.0
    for value in values:
        equity += float(value)
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return round(float(worst), int(digits))


def max_drawdown_from_equity(values: Iterable[float], *, digits: int = 4) -> float:
    peak = 0.0
    worst = 0.0
    for value in values:
        current = float(value)
        peak = max(peak, current)
        worst = max(worst, peak - current)
    return round(float(worst), int(digits))


def sum_float(rows: Sequence[Mapping[str, object]], key: str) -> float:
    return float(sum(float(row[key]) for row in rows))


def ratio(numerator: float, denominator: float, *, digits: int = 6) -> float:
    return round(float(numerator) / float(denominator), int(digits)) if denominator else 0.0


def rate(values: Iterable[bool], *, digits: int = 6) -> float:
    items = tuple(bool(value) for value in values)
    return round(sum(items) / len(items), int(digits)) if items else 0.0


def histogram(values: Sequence[int]) -> dict[str, int]:
    counts = Counter(int(value) for value in values)
    return {str(key): counts[key] for key in sorted(counts)}
