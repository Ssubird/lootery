"""Shared objects for Stage117 digit3 purchase gate optimization."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from experiments.stage116_digit3_dynamic_strategy.model import (
    EVAL_PERIODS,
    PRETRAIN_PERIODS,
    RANDOM_NULL_REPLICATES,
    SELECTOR_WINDOWS,
)

TUNE_PERIODS = 240
POSTERIOR_STRENGTH = 200.0
LOWER_Z = 0.5
LIFT_SCORE_WEIGHT = 20.0
OBSERVED_ROI_WEIGHT = 0.25
TOP_GATE_ROWS = 12
DECISION_LOG_LIMIT = 120


@dataclass(frozen=True)
class Config:
    lotteries: tuple[str, ...]
    output_dir: Path
    eval_periods: int = EVAL_PERIODS
    pretrain_periods: int = PRETRAIN_PERIODS
    tune_periods: int = TUNE_PERIODS
    random_null_replicates: int = RANDOM_NULL_REPLICATES


@dataclass(frozen=True)
class GateConfig:
    name: str
    tier: str
    score_mode: str
    min_expected_roi: float
    min_lower_roi: float
    min_lift: float
    allow_buy: bool = True


def gate_configs() -> tuple[GateConfig, ...]:
    return (
        GateConfig(name="NO_BUY", tier="all", score_mode="none", min_expected_roi=0.0, min_lower_roi=0.0, min_lift=0.0, allow_buy=False),
        GateConfig(name="micro_expected_loose", tier="micro30", score_mode="expected", min_expected_roi=-0.10, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="micro_expected_mid", tier="micro30", score_mode="expected", min_expected_roi=-0.05, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="micro_expected_positive", tier="micro30", score_mode="expected", min_expected_roi=0.0, min_lower_roi=-0.20, min_lift=0.001),
        GateConfig(name="micro_lower_mid", tier="micro30", score_mode="lower", min_expected_roi=-0.05, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="micro_lower_positive", tier="micro30", score_mode="lower", min_expected_roi=0.0, min_lower_roi=-0.20, min_lift=0.001),
        GateConfig(name="micro_hybrid_loose", tier="micro30", score_mode="hybrid", min_expected_roi=-0.10, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="micro_hybrid_mid", tier="micro30", score_mode="hybrid", min_expected_roi=-0.05, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="micro_hybrid_strict", tier="micro30", score_mode="hybrid", min_expected_roi=0.0, min_lower_roi=-0.10, min_lift=0.002),
        GateConfig(name="budget_expected_mid", tier="budget100", score_mode="expected", min_expected_roi=-0.05, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="budget_lower_mid", tier="budget100", score_mode="lower", min_expected_roi=-0.05, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="budget_hybrid_mid", tier="budget100", score_mode="hybrid", min_expected_roi=-0.05, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="all_expected_mid", tier="all", score_mode="expected", min_expected_roi=-0.05, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="all_lower_mid", tier="all", score_mode="lower", min_expected_roi=-0.05, min_lower_roi=-0.30, min_lift=0.0),
        GateConfig(name="all_hybrid_mid", tier="all", score_mode="hybrid", min_expected_roi=-0.05, min_lower_roi=-0.30, min_lift=0.0),
    )
