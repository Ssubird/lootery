"""Explainable reward scorer for Keno8 ticket portfolios."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.data.repositories import Draw
from co_data_mingpan.evaluation.roi import pseudo_roi_score


@dataclass(frozen=True)
class TicketRewardConfig:
    model_probability_weight: float = 0.46
    diversity_weight: float = 0.14
    zone_balance_weight: float = 0.14
    odd_even_weight: float = 0.10
    tail_balance_weight: float = 0.08
    heat_balance_weight: float = 0.08
    roi_weight: float = 0.0
    roi_play: str | None = None
    roi_multiplier: int = 1
    duplicate_penalty_weight: float = 0.20
    extreme_penalty_weight: float = 0.16
    zone_size: int = 10
    heat_window: int = 32


@dataclass(frozen=True)
class TicketRewardBreakdown:
    total: float
    components: Mapping[str, float]


def unique_ticket(ticket: Sequence[int]) -> tuple[int, ...]:
    values = tuple(sorted(set(int(number) for number in ticket)))
    for number in values:
        if number < KENO8_MIN_NUMBER or number > KENO8_MAX_NUMBER:
            raise ValueError(f"ticket number out of range: {number}")
    return values


def _prob_array(probabilities: Sequence[float]) -> np.ndarray:
    arr = np.asarray(probabilities, dtype=np.float64)
    if arr.shape != (KENO8_MAX_NUMBER - KENO8_MIN_NUMBER + 1,):
        raise ValueError(f"expected 80 probabilities, got {arr.shape}")
    return np.clip(arr, 1e-6, 1.0 - 1e-6)


def model_probability_score(ticket: Sequence[int], probabilities: Sequence[float]) -> float:
    arr = _prob_array(probabilities)
    values = [arr[number - KENO8_MIN_NUMBER] for number in unique_ticket(ticket)]
    if not values:
        return 0.0
    # Normalize by expected 0.25 marginal probability. Values above 0.25 are
    # rewarded but clipped to avoid letting one component dominate everything.
    return float(np.clip(np.mean(values) / 0.25, 0.0, 2.0) / 2.0)


def diversity_score(ticket: Sequence[int]) -> float:
    values = unique_ticket(ticket)
    if len(values) <= 1:
        return 0.0
    gaps = [right - left for left, right in zip(values, values[1:])]
    min_gap = min(gaps) if gaps else 0
    span = values[-1] - values[0]
    gap_score = min(1.0, min_gap / 4.0)
    span_score = min(1.0, span / 60.0)
    return float(0.45 * gap_score + 0.55 * span_score)


def zone_balance_score(ticket: Sequence[int], zone_size: int = 10) -> float:
    values = unique_ticket(ticket)
    if not values:
        return 0.0
    counts = Counter((number - 1) // zone_size for number in values)
    max_allowed = math.ceil(len(values) / 3)
    concentration_penalty = max(0, max(counts.values()) - max_allowed) / max(1, len(values) - max_allowed)
    used_zone_score = len(counts) / min(8, len(values))
    return float(np.clip(0.7 * used_zone_score + 0.3 * (1.0 - concentration_penalty), 0.0, 1.0))


def odd_even_score(ticket: Sequence[int]) -> float:
    values = unique_ticket(ticket)
    if not values:
        return 0.0
    odd = sum(number % 2 for number in values)
    target = len(values) / 2.0
    return float(np.clip(1.0 - abs(odd - target) / target, 0.0, 1.0))


def tail_balance_score(ticket: Sequence[int]) -> float:
    values = unique_ticket(ticket)
    if not values:
        return 0.0
    tails = Counter(number % 10 for number in values)
    duplicate_tail_penalty = sum(max(0, count - 1) for count in tails.values()) / len(values)
    return float(np.clip(1.0 - duplicate_tail_penalty, 0.0, 1.0))


def heat_balance_score(ticket: Sequence[int], draws: Sequence[Draw], heat_window: int = 32) -> float:
    values = unique_ticket(ticket)
    if not values or not draws:
        return 0.5
    counter: Counter[int] = Counter()
    for draw in draws[-heat_window:]:
        counter.update(draw.numbers)
    frequencies = np.asarray([counter.get(number, 0) for number in range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1)], dtype=np.float64)
    if frequencies.max() == frequencies.min():
        return 0.5
    hot_threshold = np.quantile(frequencies, 0.75)
    cold_threshold = np.quantile(frequencies, 0.25)
    hot = sum(counter.get(number, 0) >= hot_threshold for number in values)
    cold = sum(counter.get(number, 0) <= cold_threshold for number in values)
    mid = len(values) - hot - cold
    # Prefer a mix instead of all-hot or all-cold.
    ideal_hot = max(1, round(len(values) * 0.35))
    ideal_cold = max(1, round(len(values) * 0.25))
    hot_term = 1.0 - abs(hot - ideal_hot) / max(ideal_hot, len(values) - ideal_hot, 1)
    cold_term = 1.0 - abs(cold - ideal_cold) / max(ideal_cold, len(values) - ideal_cold, 1)
    mid_term = min(1.0, mid / max(1, len(values) * 0.25))
    return float(np.clip(0.4 * hot_term + 0.35 * cold_term + 0.25 * mid_term, 0.0, 1.0))


def duplicate_penalty(ticket: Sequence[int], previous_tickets: Sequence[Sequence[int]] = ()) -> float:
    values = set(unique_ticket(ticket))
    if not previous_tickets or not values:
        return 0.0
    max_overlap = max(len(values & set(unique_ticket(other))) / len(values) for other in previous_tickets)
    return float(max_overlap)


def extreme_pattern_penalty(ticket: Sequence[int], zone_size: int = 10) -> float:
    values = unique_ticket(ticket)
    if not values:
        return 1.0
    penalty = 0.0
    counts = Counter((number - 1) // zone_size for number in values)
    if max(counts.values()) >= max(4, len(values) - 1):
        penalty += 0.45
    longest_run = 1
    current_run = 1
    for left, right in zip(values, values[1:]):
        if right == left + 1:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 1
    if longest_run >= 4:
        penalty += 0.25
    if all(number % 2 == values[0] % 2 for number in values):
        penalty += 0.20
    if len({number % 10 for number in values}) <= max(2, len(values) // 3):
        penalty += 0.10
    return float(np.clip(penalty, 0.0, 1.0))


def score_ticket(
    ticket: Sequence[int],
    probabilities: Sequence[float],
    draws: Sequence[Draw] = (),
    previous_tickets: Sequence[Sequence[int]] = (),
    config: TicketRewardConfig | None = None,
) -> TicketRewardBreakdown:
    cfg = config or TicketRewardConfig()
    components = {
        "model_probability": model_probability_score(ticket, probabilities),
        "diversity": diversity_score(ticket),
        "zone_balance": zone_balance_score(ticket, cfg.zone_size),
        "odd_even": odd_even_score(ticket),
        "tail_balance": tail_balance_score(ticket),
        "heat_balance": heat_balance_score(ticket, draws, cfg.heat_window),
        "duplicate_penalty": duplicate_penalty(ticket, previous_tickets),
        "extreme_penalty": extreme_pattern_penalty(ticket, cfg.zone_size),
    }
    if cfg.roi_weight > 0.0 and cfg.roi_play:
        try:
            components["roi"] = pseudo_roi_score(ticket, probabilities, play=cfg.roi_play, multiplier=cfg.roi_multiplier)
        except ValueError:
            # ROI is play-size specific; keep reward usable for Top8/Top12 portfolios.
            components["roi"] = 0.0
    else:
        components["roi"] = 0.0
    positive = (
        cfg.model_probability_weight * components["model_probability"]
        + cfg.diversity_weight * components["diversity"]
        + cfg.zone_balance_weight * components["zone_balance"]
        + cfg.odd_even_weight * components["odd_even"]
        + cfg.tail_balance_weight * components["tail_balance"]
        + cfg.heat_balance_weight * components["heat_balance"]
        + cfg.roi_weight * components["roi"]
    )
    negative = (
        cfg.duplicate_penalty_weight * components["duplicate_penalty"]
        + cfg.extreme_penalty_weight * components["extreme_penalty"]
    )
    total = float(np.clip(positive - negative, -1.0, 1.0))
    return TicketRewardBreakdown(total=total, components={key: round(value, 6) for key, value in components.items()})


def score_portfolio(
    tickets: Sequence[Sequence[int]],
    probabilities: Sequence[float],
    draws: Sequence[Draw] = (),
    config: TicketRewardConfig | None = None,
) -> dict[str, Any]:
    previous: list[tuple[int, ...]] = []
    rows = []
    for ticket in tickets:
        reward = score_ticket(ticket, probabilities, draws, previous, config)
        previous.append(unique_ticket(ticket))
        rows.append({"ticket": list(unique_ticket(ticket)), "reward": round(reward.total, 6), "components": dict(reward.components)})
    return {
        "ticket_count": len(rows),
        "avg_reward": round(float(np.mean([row["reward"] for row in rows])) if rows else 0.0, 6),
        "tickets": rows,
    }
