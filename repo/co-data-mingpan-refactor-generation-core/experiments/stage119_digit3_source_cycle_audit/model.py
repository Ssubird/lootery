"""Shared model objects for Stage119 digit3 source/cycle audit."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from co_data_mingpan.multi_lottery.specs import BASE_STAKE, THREED_PRIZES

TUNE_PERIODS = 240
EVAL_PERIODS = 240
SOURCE_HISTORY = 720
TOP_ROWS = 18
WIDTH_VALUES = tuple(range(2, 10))
BUDGETS = {
    "micro30": (8, 30),
    "budget100": (31, 100),
    "budget200": (151, 250),
}
POSITION_NAMES = ("hundreds", "tens", "ones")


@dataclass(frozen=True)
class Config:
    lotteries: tuple[str, ...]
    output_dir: Path
    tune_periods: int = TUNE_PERIODS
    eval_periods: int = EVAL_PERIODS


@dataclass(frozen=True)
class SourceSpec:
    name: str
    kind: str
    window: int
    mod: int = 0


@dataclass(frozen=True)
class Candidate:
    name: str
    tier: str
    sources: tuple[str, str, str]
    widths: tuple[int, int, int]


@dataclass(frozen=True)
class Panel:
    rows: tuple[dict, ...]
    all_indices: tuple[int, ...]
    tune_offsets: tuple[int, ...]
    eval_offsets: tuple[int, ...]
    candidates: tuple[Candidate, ...]
    vectors: dict[tuple[str, int, int], object]


def ticket_count(widths: tuple[int, int, int]) -> int:
    total = 1
    for width in widths:
        total *= width
    return total


def stake_per_period(widths: tuple[int, int, int]) -> float:
    return float(ticket_count(widths) * BASE_STAKE)


def random_hit_rate(widths: tuple[int, int, int]) -> float:
    total = 1.0
    for width in widths:
        total *= float(width) / 10.0
    return total


def breakeven_hit_rate(widths: tuple[int, int, int]) -> float:
    return stake_per_period(widths) / THREED_PRIZES["zhixuan"]


def width_label(widths: tuple[int, int, int]) -> str:
    return "x".join(str(width) for width in widths)
