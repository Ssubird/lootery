"""Decision gate for calibrated probability outputs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CalibrationGateDecision:
    allowed: bool
    reason: str
    train_ece: float
    holdout_ece: float
    ece_threshold: float
    relative_limit: float
    brier_skill_score: float | None = None


def gate_by_calibration(
    *,
    train_ece: float,
    holdout_ece: float,
    ece_threshold: float = 0.05,
    relative_limit: float = 1.20,
    brier_skill_score: float | None = None,
) -> CalibrationGateDecision:
    if train_ece < 0 or holdout_ece < 0:
        raise ValueError("ECE values must be non-negative")
    if ece_threshold <= 0:
        raise ValueError("ece_threshold must be positive")
    if relative_limit <= 1.0:
        raise ValueError("relative_limit must be greater than 1")
    if brier_skill_score is not None and brier_skill_score <= 0:
        return CalibrationGateDecision(False, "brier_skill_not_positive", float(train_ece), float(holdout_ece), float(ece_threshold), float(relative_limit), float(brier_skill_score))
    if holdout_ece > ece_threshold:
        return CalibrationGateDecision(
            allowed=False,
            reason="holdout_ece_exceeds_absolute_threshold",
            train_ece=float(train_ece),
            holdout_ece=float(holdout_ece),
            ece_threshold=float(ece_threshold),
            relative_limit=float(relative_limit),
            brier_skill_score=brier_skill_score,
        )
    if train_ece > 0 and holdout_ece > train_ece * relative_limit:
        return CalibrationGateDecision(
            allowed=False,
            reason="holdout_ece_degraded_vs_train",
            train_ece=float(train_ece),
            holdout_ece=float(holdout_ece),
            ece_threshold=float(ece_threshold),
            relative_limit=float(relative_limit),
            brier_skill_score=brier_skill_score,
        )
    return CalibrationGateDecision(
        allowed=True,
        reason="calibration_within_gate",
        train_ece=float(train_ece),
        holdout_ece=float(holdout_ece),
        ece_threshold=float(ece_threshold),
        relative_limit=float(relative_limit),
        brier_skill_score=brier_skill_score,
    )
