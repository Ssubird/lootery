"""Dataclasses for xuan5 ticket policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from co_data_mingpan.evaluation.xuan5_scoring import ScoreWeights

TOP_POOL_SIZE = 20
DEFAULT_CALIBRATION_WINDOW = 120
DEFAULT_MIN_HISTORY = 40


@dataclass(frozen=True)
class Xuan5TicketPolicyConfig:
    base_model: str = "gpt_data"
    front_model: str = "front8_companion_fill_data"
    residual_model: str = "gpt_data_residual"
    ret_model: str = "ret_v2_blend_gpt_data"
    mingpan_model: str = "calibrated_mingpan_companion"
    top_pool_size: int = TOP_POOL_SIZE
    calibration_window: int = DEFAULT_CALIBRATION_WINDOW
    min_history: int = DEFAULT_MIN_HISTORY
    smoothing: float = 24.0
    prior: float = 0.25
    score_weights: ScoreWeights = field(default_factory=ScoreWeights)


@dataclass(frozen=True)
class TicketFeatures:
    ticket: tuple[int, ...]
    rank_sum: int
    rank_product: int
    consensus_sum: int
    anchor_count: int
    front5_count: int
    backfill_count: int
    neighbor_count: int
    mingpan_only_count: int
    ret_only_count: int
    zone_score: float
    odd_even_score: float
    span_score: float
    tail_score: float
    ev_roi: float
    prob_ge3: float
    prob_ge4: float
    prob_hit5: float


@dataclass(frozen=True)
class TicketDecision:
    period: str
    policy: str
    ticket: tuple[int, ...]
    score: float
    features: TicketFeatures


@dataclass(frozen=True)
class PolicyContext:
    rankings: Mapping[str, Sequence[int]]
    probabilities: Mapping[int, float]
    config: Xuan5TicketPolicyConfig
    base_map: Mapping[int, int]
    consensus: Mapping[int, int]
    neighbor_numbers: frozenset[int]
    mingpan_only: frozenset[int]
    ret_only: frozenset[int]
