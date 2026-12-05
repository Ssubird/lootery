"""Exact payout statistics for concrete Keno8 bet structures.

The question a ticket structure answers
---------------------------------------
Fixed-odds Keno8 returns ~57.5 % of stake for *every* play type, so no structure can
change expected value. What a structure chooses is the **shape**: how often you win
anything, how often you win the top tier, how big the best case is, and how volatile
the result is. Those four differ enormously, and they are what a player should
actually be selecting on.

Two structures are modelled exactly:

``fushi`` (复式)
    One set of ``covered`` numbers; every C(covered, play) subset is a ticket.
    Correlated by construction: a cluster hit pays many tickets at once.

``independent``
    ``tickets`` disjoint k-subsets drawn from the pool, i.e. the same money spent on
    unrelated tickets. Higher chance of *something*, lower chance of a simultaneous
    multi-ticket hit.

Everything is enumerated over the hypergeometric hit count, so the numbers are exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import comb
from typing import Sequence

from co_data_mingpan.evaluation.keno8_math import (
    BASE_STAKE,
    DRAW_SIZE,
    OFFICIAL_PRIZES,
    POOL_SIZE,
    prize_for_hits,
)


@dataclass(frozen=True)
class StructureStats:
    """Exact properties of one ticket structure."""

    label: str
    play: int
    tickets: int
    covered: int
    stake: float
    rtp: float
    expected_payout: float
    p_any_prize: float
    p_top_tier: float
    max_payout: float
    payout_sd: float
    payout_p95: float

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "label": self.label,
            "play": self.play,
            "tickets": self.tickets,
            "covered": self.covered,
            "stake": round(self.stake, 4),
            "rtp": round(self.rtp, 6),
            "expected_payout": round(self.expected_payout, 6),
            "p_any_prize": round(self.p_any_prize, 9),
            "p_top_tier": round(self.p_top_tier, 12),
            "max_payout": round(self.max_payout, 2),
            "payout_sd": round(self.payout_sd, 4),
            "payout_p95": round(self.payout_p95, 4),
        }


def top_tier_prize(play: int) -> float:
    """Largest single-ticket prize for this play type."""
    return float(max(OFFICIAL_PRIZES[play].values()))


def hit_pmf(covered: int) -> list[float]:
    """P(h of the ``covered`` numbers are among the 20 drawn)."""
    if not 1 <= covered <= POOL_SIZE:
        raise ValueError("covered must be within 1..80")
    denom = comb(POOL_SIZE, covered)
    return [
        comb(DRAW_SIZE, h) * comb(POOL_SIZE - DRAW_SIZE, covered - h) / denom
        for h in range(0, min(covered, DRAW_SIZE) + 1)
    ]


def fushi_payout(covered: int, play: int, hits: int) -> float:
    """Total payout of the whole 复式 when ``hits`` of ``covered`` are drawn."""
    if not 0 <= hits <= covered:
        raise ValueError("hits must be within 0..covered")
    total = 0.0
    for j in range(0, min(hits, play) + 1):
        ways = comb(hits, j) * comb(covered - hits, play - j)
        if ways:
            total += ways * prize_for_hits(play, j)
    return total


def fushi_stats(covered: int, play: int) -> StructureStats:
    """复式: all C(covered, play) subsets of one ``covered``-number set."""
    if play > covered:
        raise ValueError("play cannot exceed covered")
    pmf = hit_pmf(covered)
    pairs = [(prob, fushi_payout(covered, play, h)) for h, prob in enumerate(pmf) if prob > 0]
    return _summarise(
        label=f"{covered}号码 选{play} 复式",
        play=play,
        tickets=comb(covered, play),
        covered=covered,
        pairs=pairs,
        top_tier=top_tier_prize(play),
    )


def independent_stats(play: int, tickets: int) -> StructureStats:
    """``tickets`` independent k-tickets on disjoint numbers."""
    if play * tickets > POOL_SIZE:
        raise ValueError("tickets * play exceeds the pool")
    single = hit_pmf(play)
    single_payouts = [(single[h], prize_for_hits(play, h)) for h in range(len(single))]
    dist: dict[float, float] = {0.0: 1.0}
    for _ in range(tickets):
        nxt: dict[float, float] = {}
        for value, prob in dist.items():
            for prob_hit, prize in single_payouts:
                if prob_hit == 0.0:
                    continue
                nxt[value + prize] = nxt.get(value + prize, 0.0) + prob * prob_hit
        dist = nxt
    # ``dist`` maps payout -> probability; ``_summarise`` expects (probability, payout).
    pairs = [(prob, payout) for payout, prob in dist.items()]
    return _summarise(
        label=f"{tickets}张独立 选{play}",
        play=play,
        tickets=tickets,
        covered=play * tickets,
        pairs=pairs,
        top_tier=top_tier_prize(play),
    )


def _summarise(
    *,
    label: str,
    play: int,
    tickets: int,
    covered: int,
    pairs: Sequence[tuple[float, float]],
    top_tier: float,
) -> StructureStats:
    stake = tickets * BASE_STAKE
    total_p = sum(prob for prob, _ in pairs)
    if abs(total_p - 1.0) > 1e-6:
        raise ValueError(f"{label}: payout distribution does not sum to 1 ({total_p})")
    ev = sum(prob * payout for prob, payout in pairs)
    p_any = sum(prob for prob, payout in pairs if payout > 0)
    p_top = sum(prob for prob, payout in pairs if payout >= top_tier)
    ordered = sorted(pairs, key=lambda item: item[1])
    cumulative = 0.0
    p95 = 0.0
    for prob, payout in ordered:
        cumulative += prob
        if cumulative >= 0.95:
            p95 = payout
            break
    variance = sum(prob * (payout - ev) ** 2 for prob, payout in pairs)
    return StructureStats(
        label=label,
        play=play,
        tickets=tickets,
        covered=covered,
        stake=stake,
        rtp=ev / stake if stake else 0.0,
        expected_payout=ev,
        p_any_prize=p_any,
        p_top_tier=p_top,
        max_payout=max(payout for _, payout in pairs),
        payout_sd=math.sqrt(max(0.0, variance)),
        payout_p95=p95,
    )


def compare(structures: Sequence[StructureStats]) -> list[dict[str, object]]:
    """Tabulate structures; expected value is identical, so shape is the decision."""
    return [item.as_dict() for item in structures]


__all__ = [
    "StructureStats",
    "compare",
    "fushi_payout",
    "fushi_stats",
    "hit_pmf",
    "independent_stats",
    "top_tier_prize",
]
