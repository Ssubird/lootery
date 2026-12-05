"""Shared model objects for Stage116 dynamic digit3 strategy routing."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.multi_lottery.specs import BASE_STAKE, THREED_PRIZES
from experiments.stage115_digit3_positional_optimizer.rules import DIGITS

POSITION_NAMES = ("hundreds", "tens", "ones")
RANK_WINDOWS = (30, 60, 120, 180, 365, 720)
SELECTOR_WINDOWS = (30, 60, 120, 240)
BUDGETS = {
    "micro30": (8, 30),
    "budget100": (31, 100),
    "budget150": (101, 150),
}
EVAL_PERIODS = 240
PRETRAIN_PERIODS = 720
RANDOM_NULL_REPLICATES = 500
TOP_FIXED_PER_TIER = 1
DECISION_LOG_LIMIT = 240


@dataclass(frozen=True)
class Config:
    lotteries: tuple[str, ...]
    output_dir: Path
    eval_periods: int = EVAL_PERIODS
    pretrain_periods: int = PRETRAIN_PERIODS
    random_null_replicates: int = RANDOM_NULL_REPLICATES


@dataclass(frozen=True)
class Candidate:
    name: str
    tier: str
    rules: tuple[str, str, str]
    window: int
    widths: tuple[int, int, int]


@dataclass(frozen=True)
class Selector:
    name: str
    metric: str
    aggregator: str
    threshold: float
    tier: str
    windows: tuple[int, ...] = SELECTOR_WINDOWS


@dataclass(frozen=True)
class Panel:
    rows: Sequence[Mapping[str, Any]]
    period_indices: tuple[int, ...]
    eval_offsets: tuple[int, ...]
    candidates: tuple[Candidate, ...]
    hit: np.ndarray
    net: np.ndarray
    hit_cum: np.ndarray
    net_cum: np.ndarray
    stakes: np.ndarray
    tickets: np.ndarray
    random_hit: np.ndarray
    breakeven_hit: np.ndarray
    action_indices_by_tier: Mapping[str, np.ndarray]


def ticket_count(widths: tuple[int, int, int]) -> int:
    return math.prod(widths)


def stake_per_period(widths: tuple[int, int, int]) -> float:
    return float(ticket_count(widths) * BASE_STAKE)


def random_hit_rate(widths: tuple[int, int, int]) -> float:
    return math.prod(width / len(DIGITS) for width in widths)


def breakeven_hit_rate(widths: tuple[int, int, int]) -> float:
    return stake_per_period(widths) / THREED_PRIZES["zhixuan"]


def width_label(widths: tuple[int, int, int]) -> str:
    return "x".join(str(value) for value in widths)


def max_drawdown(nets: Sequence[float]) -> float:
    cumulative = peak = drawdown = 0.0
    for value in nets:
        cumulative += float(value)
        peak = max(peak, cumulative)
        drawdown = max(drawdown, peak - cumulative)
    return drawdown


def mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0
