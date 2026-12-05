"""GRPO-like group ranking optimizer for ticket sampling distributions.

This module intentionally optimizes a sampling distribution over 80 numbers, not
an end-to-end lottery predictor.  It is only suitable after the reward model and
walk-forward evaluation are stable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.data.repositories import Draw
from co_data_mingpan.models.reward_model import TicketRewardConfig, score_ticket
from co_data_mingpan.sampler.constraints import TicketConstraints, is_valid_ticket
from co_data_mingpan.sampler.ticket_sampler import sample_one

NUMBER_COUNT = KENO8_MAX_NUMBER - KENO8_MIN_NUMBER + 1


@dataclass(frozen=True)
class GRPOConfig:
    iterations: int = 60
    group_size: int = 32
    learning_rate: float = 0.04
    entropy_bonus: float = 0.004
    top_pool: int | None = 44
    seed: int = 20260513
    min_probability: float = 1e-4
    max_probability: float = 0.999


@dataclass(frozen=True)
class GRPOResult:
    probabilities: tuple[float, ...]
    ranking: tuple[int, ...]
    trace: tuple[dict[str, float], ...]


def logits_from_probabilities(probabilities: Sequence[float]) -> np.ndarray:
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    if probs.shape != (NUMBER_COUNT,):
        raise ValueError(f"expected 80 probabilities, got {probs.shape}")
    return np.log(probs / (1.0 - probs))


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def ranking_from_probabilities(probabilities: Sequence[float]) -> tuple[int, ...]:
    probs = np.asarray(probabilities, dtype=np.float64)
    return tuple(int(index + KENO8_MIN_NUMBER) for index in np.argsort(-probs))


def grpo_optimize_distribution(
    base_probabilities: Sequence[float],
    draws: Sequence[Draw] = (),
    constraints: TicketConstraints | None = None,
    reward_config: TicketRewardConfig | None = None,
    config: GRPOConfig | None = None,
) -> GRPOResult:
    """Perform a lightweight group-relative policy update.

    Each iteration samples a group of valid tickets, scores them with the reward
    model, normalizes rewards inside the group, and nudges selected numbers up or
    down according to their relative advantage.  This is not PPO; it is a small
    GRPO-inspired ranker that is easy to inspect and ablate.
    """
    cfg = config or GRPOConfig()
    ticket_cfg = constraints or TicketConstraints()
    rng = np.random.default_rng(cfg.seed)
    logits = logits_from_probabilities(base_probabilities)
    trace: list[dict[str, float]] = []

    for _iteration in range(cfg.iterations):
        probs = np.clip(sigmoid(logits), cfg.min_probability, cfg.max_probability)
        tickets = []
        rewards = []
        attempts = 0
        while len(tickets) < cfg.group_size and attempts < cfg.group_size * 40:
            attempts += 1
            ticket = sample_one(rng, probs, ticket_cfg, top_pool=cfg.top_pool)
            if not is_valid_ticket(ticket, ticket_cfg):
                continue
            tickets.append(ticket)
            rewards.append(score_ticket(ticket, probs, draws, (), reward_config).total)
        if not tickets:
            break
        reward_arr = np.asarray(rewards, dtype=np.float64)
        baseline = float(reward_arr.mean())
        scale = float(reward_arr.std()) + 1e-6
        advantages = (reward_arr - baseline) / scale
        grad = np.zeros(NUMBER_COUNT, dtype=np.float64)
        for ticket, advantage in zip(tickets, advantages):
            selected = np.asarray([number - KENO8_MIN_NUMBER for number in ticket], dtype=np.int64)
            grad -= float(advantage) * probs / max(1, ticket_cfg.size)
            grad[selected] += float(advantage) / max(1, ticket_cfg.size)
        grad /= max(1, len(tickets))
        # A tiny entropy pull prevents collapse to one fixed template.
        entropy_grad = -(probs * np.log(probs + 1e-9) + (1.0 - probs) * np.log(1.0 - probs + 1e-9))
        entropy_grad = entropy_grad - float(entropy_grad.mean())
        logits += cfg.learning_rate * (grad + cfg.entropy_bonus * entropy_grad)
        trace.append({
            "avg_reward": round(baseline, 6),
            "max_reward": round(float(reward_arr.max()), 6),
            "min_reward": round(float(reward_arr.min()), 6),
            "sampled": float(len(tickets)),
        })

    final_probs = np.clip(sigmoid(logits), cfg.min_probability, cfg.max_probability)
    return GRPOResult(
        probabilities=tuple(float(value) for value in final_probs),
        ranking=ranking_from_probabilities(final_probs),
        trace=tuple(trace),
    )
