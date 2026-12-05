"""Shared objects for Stage119 multi-play adaptive prediction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from co_data_mingpan.multi_lottery.plays import PlayConfig

WINDOWS = (30, 60, 120, 240)
SET_RULES = ("hot", "cold", "gap", "recent", "neighbor", "mirror", "pair")
SPECIAL_RULES = ("hot", "cold", "gap", "recent", "neighbor")
DIGIT_RULES = ("hot", "cold", "gap", "recent", "transition", "neighbor", "mirror", "sum_mod")
DIGIT_MIXED_RULES = (
    ("hot", "cold", "gap"),
    ("gap", "hot", "cold"),
    ("transition", "hot", "gap"),
    ("neighbor", "transition", "hot"),
    ("mirror", "gap", "hot"),
    ("sum_mod", "hot", "cold"),
)
TUNE_PERIODS = 240
EVAL_PERIODS = 240
TOP_ROWS = 10
TICKET_PREVIEW = 80
BASE_STAKE = 2.0


@dataclass(frozen=True)
class Config:
    lotteries: tuple[str, ...]
    output_dir: Path
    tune_periods: int = TUNE_PERIODS
    eval_periods: int = EVAL_PERIODS


@dataclass(frozen=True)
class Candidate:
    lottery: str
    name: str
    family: str
    play: str
    mode: str
    window: int
    main_rule: str = ""
    special_rule: str = ""
    position_rules: tuple[str, ...] = ()
    widths: tuple[int, ...] = ()
    pool_size: int = 0
    play_config: PlayConfig | None = None
    meta: dict[str, Any] | None = None


@dataclass(frozen=True)
class SegmentResult:
    periods: int
    hit_count: int
    total_stake: float
    total_gross: float
    total_net: float
    roi: float
    payout_rate: float
    avg_ticket_count: float
