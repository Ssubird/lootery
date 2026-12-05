"""Reward-guided ticket portfolio sampler."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Sequence

import numpy as np

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.data.repositories import Draw
from co_data_mingpan.models.reward_model import TicketRewardConfig, score_ticket, score_portfolio
from co_data_mingpan.sampler.constraints import TicketConstraints, is_valid_ticket, normalize_ticket

ALL_NUMBERS = np.arange(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1)


@dataclass(frozen=True)
class TicketCandidate:
    ticket: tuple[int, ...]
    reward: float
    metadata: dict[str, Any]


def _stable_seed(seed: int, salt: str) -> int:
    text = f"{seed}|{salt}".encode("utf-8")
    return int(hashlib.sha256(text).hexdigest()[:8], 16)


def probabilities_from_ranking(ranking: Sequence[int], floor: float = 0.02, decay: float = 0.055) -> np.ndarray:
    scores = np.full(len(ALL_NUMBERS), floor, dtype=np.float64)
    for rank, number in enumerate(ranking, start=1):
        if KENO8_MIN_NUMBER <= int(number) <= KENO8_MAX_NUMBER:
            scores[int(number) - KENO8_MIN_NUMBER] += np.exp(-decay * (rank - 1))
    # Keep the mean close to a Keno 20/80 marginal probability for reward scaling.
    scores = scores / scores.sum() * 20.0
    return np.clip(scores / max(scores.max(), 1e-6), 1e-4, 1.0)


def _sampling_weights(probabilities: Sequence[float], top_pool: int | None = None) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (len(ALL_NUMBERS),):
        raise ValueError(f"expected 80 probabilities, got {probs.shape}")
    probs = np.clip(probs, 1e-9, None)
    if top_pool is not None and 0 < top_pool < len(probs):
        keep = np.argsort(-probs)[:top_pool]
        masked = np.zeros_like(probs)
        masked[keep] = probs[keep]
        probs = masked + 1e-9
    return probs / probs.sum()


def sample_one(
    rng: np.random.Generator,
    probabilities: Sequence[float],
    constraints: TicketConstraints,
    top_pool: int | None = 40,
) -> tuple[int, ...]:
    weights = _sampling_weights(probabilities, top_pool)
    choice = rng.choice(ALL_NUMBERS, size=constraints.size, replace=False, p=weights)
    return normalize_ticket(choice.tolist())


def generate_ticket_portfolio(
    probabilities: Sequence[float],
    draws: Sequence[Draw] = (),
    ticket_count: int = 10,
    candidate_count: int = 2000,
    constraints: TicketConstraints | None = None,
    reward_config: TicketRewardConfig | None = None,
    seed: int = 20260513,
    top_pool: int | None = 40,
) -> list[TicketCandidate]:
    cfg = constraints or TicketConstraints()
    rng = np.random.default_rng(_stable_seed(seed, f"tickets-{ticket_count}-{candidate_count}"))
    candidates: list[TicketCandidate] = []
    selected: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    # Always include greedy high-probability anchors as candidate material.
    probs = np.asarray(probabilities, dtype=np.float64)
    greedy = tuple(sorted((np.argsort(-probs)[: cfg.size] + KENO8_MIN_NUMBER).tolist()))
    initial = [greedy]

    for ticket in initial:
        if ticket not in seen:
            seen.add(ticket)
            reward = score_ticket(ticket, probabilities, draws, (), reward_config)
            candidates.append(TicketCandidate(ticket=ticket, reward=reward.total, metadata={"source": "greedy"}))

    attempts = 0
    while attempts < candidate_count:
        attempts += 1
        ticket = sample_one(rng, probabilities, cfg, top_pool)
        if ticket in seen:
            continue
        seen.add(ticket)
        if not is_valid_ticket(ticket, cfg):
            continue
        reward = score_ticket(ticket, probabilities, draws, (), reward_config)
        candidates.append(TicketCandidate(ticket=ticket, reward=reward.total, metadata={"source": "sample"}))

    candidates.sort(key=lambda row: (-row.reward, row.ticket))
    result: list[TicketCandidate] = []
    for candidate in candidates:
        if len(result) >= ticket_count:
            break
        current_existing = [row.ticket for row in result]
        if not is_valid_ticket(candidate.ticket, cfg, current_existing):
            continue
        adjusted = score_ticket(candidate.ticket, probabilities, draws, current_existing, reward_config)
        result.append(TicketCandidate(candidate.ticket, adjusted.total, {**candidate.metadata, "adjusted": True}))

    # If constraints are too tight, relax only the portfolio-overlap requirement.
    if len(result) < ticket_count:
        for candidate in candidates:
            if len(result) >= ticket_count:
                break
            if candidate.ticket in {row.ticket for row in result}:
                continue
            if is_valid_ticket(candidate.ticket, cfg, ()):  # no overlap check
                result.append(candidate)
    return result


def portfolio_report(
    probabilities: Sequence[float],
    draws: Sequence[Draw] = (),
    ticket_count: int = 10,
    candidate_count: int = 2000,
    constraints: TicketConstraints | None = None,
    reward_config: TicketRewardConfig | None = None,
    seed: int = 20260513,
    top_pool: int | None = 40,
) -> dict[str, Any]:
    candidates = generate_ticket_portfolio(
        probabilities=probabilities,
        draws=draws,
        ticket_count=ticket_count,
        candidate_count=candidate_count,
        constraints=constraints,
        reward_config=reward_config,
        seed=seed,
        top_pool=top_pool,
    )
    tickets = [candidate.ticket for candidate in candidates]
    report = score_portfolio(tickets, probabilities, draws, reward_config)
    by_ticket = {tuple(row["ticket"]): row for row in report["tickets"]}
    for candidate in candidates:
        by_ticket[candidate.ticket]["sampler_metadata"] = candidate.metadata
    return report
