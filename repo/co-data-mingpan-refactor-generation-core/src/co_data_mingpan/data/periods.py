"""Chronological period operations independent of numeric formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class PeriodIndex:
    periods: tuple[str, ...]

    @classmethod
    def from_periods(cls, periods: Iterable[str]) -> "PeriodIndex":
        ordered = tuple(dict.fromkeys(str(period) for period in periods))
        return cls(ordered)

    def distance(self, earlier: str, later: str) -> int:
        try:
            return self.periods.index(str(later)) - self.periods.index(str(earlier))
        except ValueError as exc:
            raise KeyError(f"period not present in index: {earlier}, {later}") from exc

    def next(self, period: str) -> str:
        try:
            return self.periods[self.periods.index(str(period)) + 1]
        except (ValueError, IndexError) as exc:
            raise KeyError(f"no next period for {period}") from exc
