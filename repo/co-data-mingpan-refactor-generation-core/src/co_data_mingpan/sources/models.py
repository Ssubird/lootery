"""Unified source model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.number_utils import unique_numbers
from co_data_mingpan.sources.score_surface import ScoreSurface


@dataclass(frozen=True)
class NumberSource:
    """One line's output for one period.

    ``surface`` 是完整证据 (校准概率 + 不确定度); ``ranked_numbers`` 是它的派生量。
    surface 为 None 表示这条线**没有**可信概率 (历史不足以走 walk-forward 校准),
    下游必须按"无概率"处理, 不允许用排名反推一个假概率冒充。
    """

    name: str
    family: str
    period: str
    ranked_numbers: tuple[int, ...]
    actual_numbers: frozenset[int]
    metadata: Mapping[str, object] | None = None
    surface: ScoreSurface | None = None

    @classmethod
    def create(
        cls,
        *,
        name: str,
        family: str,
        period: str,
        ranked_numbers: Sequence[int],
        actual_numbers: frozenset[int] | None = None,
        metadata: Mapping[str, object] | None = None,
        surface: ScoreSurface | None = None,
    ) -> "NumberSource":
        numbers = unique_numbers(ranked_numbers)
        invalid = [number for number in numbers if number < KENO8_MIN_NUMBER or number > KENO8_MAX_NUMBER]
        if invalid:
            raise ValueError(f"{name} has out-of-range numbers: {invalid}")
        return cls(
            name=name,
            family=family,
            period=str(period),
            ranked_numbers=numbers,
            actual_numbers=actual_numbers or frozenset(),
            metadata=metadata,
            surface=surface,
        )

    @classmethod
    def from_surface(
        cls,
        surface: ScoreSurface,
        *,
        family: str,
        actual_numbers: frozenset[int] | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> "NumberSource":
        return cls.create(
            name=surface.source,
            family=family,
            period=surface.period,
            ranked_numbers=surface.ranked_numbers,
            actual_numbers=actual_numbers,
            metadata=metadata,
            surface=surface,
        )

    def top(self, size: int) -> tuple[int, ...]:
        return self.ranked_numbers[:size]


def validate_actual_consistency(sources: Sequence[NumberSource]) -> None:
    by_period: dict[str, frozenset[int]] = {}
    for source in sources:
        if not source.actual_numbers:
            continue
        existing = by_period.setdefault(source.period, source.actual_numbers)
        if existing != source.actual_numbers:
            raise ValueError(f"actual mismatch at {source.period}: {source.name}")
