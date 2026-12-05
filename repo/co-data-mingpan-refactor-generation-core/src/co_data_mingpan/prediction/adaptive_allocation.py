"""Adaptive per-period allocation across ranking sources (no fixed quotas).

What "智能" can honestly mean here
----------------------------------
A fixed split (3 from fusion / 2 cold / 1 residual) is a guess about relative trust
that never changes. The count taken from each source should instead fall out of what
each source is actually offering *this* period:

* **diminishing returns per source** -- the second-best number from a source is worth
  less than its best, so a source that keeps offering strong candidates keeps
  contributing and a weak source stops being used. The number of slots it wins is an
  output, not a parameter.
* **cross-source agreement** -- a number several sources rank highly is corroborated;
  one number from one source is not. This is the only sense in which combining the
  sources is better than reading one.

Honest boundary: for a fixed target whose draws are i.i.d. uniform, no allocation can
change the expected hit count (``k * 20/80``). What the allocator changes is *which*
numbers are committed, and it removes the arbitrary fixed split. Whether it also
raises the realised hit distribution is an empirical question, answered over 1 805
periods in ``analysis/a11_adaptive_allocation.py`` rather than asserted here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

POOL_SIZE = 80
DRAW_SIZE = 20
DEFAULT_DECAY = 0.55
DEFAULT_AGREEMENT_BONUS = 0.35
CONSENSUS_TOP = 20


@dataclass(frozen=True)
class AllocationDecision:
    """The chosen numbers and how many came from each source."""

    numbers: tuple[int, ...]
    counts: Mapping[str, int]
    scores: Mapping[int, float] = field(default_factory=dict)
    reason: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "numbers": list(self.numbers),
            "counts": dict(self.counts),
            "reason": self.reason,
            "top_scores": {n: round(s, 6) for n, s in list(self.scores.items())[:10]},
        }


def allocate(
    rankings: Mapping[str, Sequence[int]],
    *,
    total: int = 6,
    weights: Mapping[str, float] | None = None,
    decay: float = DEFAULT_DECAY,
    agreement_bonus: float = DEFAULT_AGREEMENT_BONUS,
    consensus_top: int = CONSENSUS_TOP,
) -> AllocationDecision:
    """Greedily allocate ``total`` slots with per-source diminishing returns.

    At every step each source offers its next unused candidate at value

        weight_s * decay ** slots_used_from_s * 1 / (K + rank)

    plus an agreement bonus when the candidate also appears in another source's
    consensus window. The winner is committed and its source's decay advances. This
    decides the per-source count automatically and adapts every period.
    """
    if total < 1:
        raise ValueError("total must be >= 1")
    if not 0.0 < decay <= 1.0:
        raise ValueError("decay must be inside (0, 1]")
    if not rankings:
        raise ValueError("at least one ranking is required")
    weights = weights or {}

    consensus: dict[int, int] = {}
    for ranking in rankings.values():
        for number in list(ranking)[:consensus_top]:
            value = int(number)
            if 1 <= value <= POOL_SIZE:
                consensus[value] = consensus.get(value, 0) + 1

    queues = {name: [int(n) for n in ranking] for name, ranking in rankings.items()}
    positions = {name: 0 for name in queues}
    used_slots = {name: 0 for name in queues}
    chosen: list[int] = []
    used: set[int] = set()
    counts = {name: 0 for name in queues}
    final_scores: dict[int, float] = {}

    while len(chosen) < total:
        best = None  # (value, name, number)
        for name, queue in queues.items():
            weight = float(weights.get(name, 1.0))
            if weight <= 0:
                continue
            rank = positions[name]
            while rank < len(queue) and queue[rank] in used:
                rank += 1
            positions[name] = rank
            if rank >= len(queue):
                continue
            number = queue[rank]
            if not 1 <= number <= POOL_SIZE:
                continue
            value = weight * (decay ** used_slots[name]) / (60.0 + rank + 1)
            value *= 1.0 + agreement_bonus * max(0, consensus.get(number, 1) - 1)
            if best is None or value > best[0] or (value == best[0] and number < best[2]):
                best = (value, name, number)
        if best is None:
            break
        value, name, number = best
        used.add(number)
        chosen.append(number)
        used_slots[name] += 1
        counts[name] += 1
        final_scores[number] = value

    ordered = sorted(chosen)
    summary = ", ".join(f"{name}={counts[name]}" for name in queues if counts[name])
    return AllocationDecision(
        numbers=tuple(ordered),
        counts=counts,
        scores={n: final_scores[n] for n in ordered if n in final_scores},
        reason=(
            f"adaptive allocation over {len(queues)} sources with decay={decay:g} "
            f"and agreement bonus={agreement_bonus:g}: {summary}"
        ),
    )


def hit_distribution(history: Sequence[int]) -> dict[str, float]:
    """Summarise realised hits: mean and the tail that the 复式 payout depends on."""
    values = [int(v) for v in history]
    n = len(values)
    if n == 0:
        return {"n": 0}
    out = {"n": n, "mean": sum(values) / n}
    for threshold in (3, 4, 5, 6):
        out[f"p_ge{threshold}"] = sum(1 for v in values if v >= threshold) / n
    return out


__all__ = [
    "AllocationDecision",
    "CONSENSUS_TOP",
    "DEFAULT_AGREEMENT_BONUS",
    "DEFAULT_DECAY",
    "allocate",
    "hit_distribution",
]
