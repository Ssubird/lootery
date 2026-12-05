"""Shared objects for Stage118 high-budget digit3 prediction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.stage115_digit3_positional_optimizer.rules import RULE_NAMES

WINDOWS = (30, 60, 120, 180, 365, 720)
WIDTHS = tuple(range(2, 10))
TUNE_PERIODS = 240
EVAL_PERIODS = 240
RANDOM_NULL_REPLICATES = 500
TOP_ROWS = 18
FORWARD_TICKET_PREVIEW = 60
BREAKEVEN_MAX_TICKETS = 520
BUDGETS = {
    "budget200": (151, 250),
    "budget350": (251, 350),
    "budget520": (351, BREAKEVEN_MAX_TICKETS),
}


@dataclass(frozen=True)
class Config:
    lotteries: tuple[str, ...]
    output_dir: Path
    tune_periods: int = TUNE_PERIODS
    eval_periods: int = EVAL_PERIODS
    random_null_replicates: int = RANDOM_NULL_REPLICATES


@dataclass(frozen=True)
class Candidate:
    name: str
    tier: str
    rules: tuple[str, str, str]
    window: int
    widths: tuple[int, int, int]


@dataclass(frozen=True)
class Panel:
    rows: Sequence[Mapping[str, Any]]
    all_indices: tuple[int, ...]
    tune_offsets: tuple[int, ...]
    eval_offsets: tuple[int, ...]
    vectors: Mapping[tuple[str, int, int, int], np.ndarray]
    candidates: tuple[Candidate, ...]


def mixed_rule_sets() -> tuple[tuple[str, str, str], ...]:
    return (
        ("hot", "cold", "gap"),
        ("gap", "hot", "cold"),
        ("cold", "gap", "hot"),
        ("transition", "hot", "gap"),
        ("neighbor", "transition", "hot"),
        ("mirror", "gap", "hot"),
        ("sum_mod", "hot", "cold"),
        ("recent", "gap", "hot"),
    )


def rule_sets() -> tuple[tuple[str, str, str], ...]:
    same_rule_sets = tuple((rule, rule, rule) for rule in RULE_NAMES)
    return same_rule_sets + mixed_rule_sets()
