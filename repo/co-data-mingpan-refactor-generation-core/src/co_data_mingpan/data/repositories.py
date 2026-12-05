"""Repositories for history, chart, and predict JSON files."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.data.json_io import read_json


@dataclass(frozen=True)
class Draw:
    period: str
    numbers: frozenset[int]
    raw: Mapping[str, Any]


class LotteryHistoryRepository:
    def __init__(self, path: Path) -> None:
        self.path = path

    def rows(self) -> list[Mapping[str, Any]]:
        rows = cached_read_json(self.path)
        if not isinstance(rows, list):
            raise TypeError(f"history must be a list: {self.path}")
        return rows

    def settled_draws(self) -> list[Draw]:
        draws = [to_draw(row) for row in self.rows() if row.get("numbers")]
        return sorted(draws, key=lambda draw: int(draw.period))

    def actual_map(self) -> dict[str, frozenset[int]]:
        return {draw.period: draw.numbers for draw in self.settled_draws()}

    def latest_settled(self) -> Draw:
        draws = self.settled_draws()
        if not draws:
            raise ValueError(f"no settled draws in {self.path}")
        return draws[-1]


class ChartRepository:
    def __init__(self, lite_path: Path, full_path: Path) -> None:
        self.lite_path = lite_path
        self.full_path = full_path

    def lite_rows(self) -> Any:
        return cached_read_json(self.lite_path)

    def full_rows(self) -> Any:
        return cached_read_json(self.full_path)


class PredictDataRepository:
    def __init__(self, path: Path) -> None:
        self.path = path

    def rows(self) -> list[Mapping[str, Any]]:
        rows = cached_read_json(self.path)
        if not isinstance(rows, list):
            raise TypeError(f"predict data must be a list: {self.path}")
        return rows

    def target_period(self) -> str:
        rows = self.rows()
        if not rows:
            raise ValueError(f"empty predict data: {self.path}")
        return str(rows[-1]["period"])


def to_draw(row: Mapping[str, Any]) -> Draw:
    period = str(row.get("period", ""))
    numbers = parse_numbers(row.get("numbers", ()))
    if not period:
        raise ValueError(f"history row missing period: {row}")
    return Draw(period=period, numbers=frozenset(numbers), raw=row)


def parse_numbers(values: Sequence[Any]) -> tuple[int, ...]:
    numbers = tuple(int(value) for value in values)
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"duplicate draw numbers: {values}")
    return numbers


def cached_read_json(path: Path) -> Any:
    resolved = Path(path).resolve()
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    payload = _cached_read_json(str(resolved), digest)
    return deepcopy(payload)


@lru_cache(maxsize=16)
def _cached_read_json(path: str, content_sha256: str) -> Any:
    _ = content_sha256
    return read_json(Path(path))
