"""The kill (杀号) model: exclusion scores with measured, calibrated reliability.

What the model does
-------------------
It scores every number for exclusion from several independent signals and returns the
K most killable, each with the signal breakdown that produced the score:

* ``hot``        -- recent frequency; the Stage72 "hobby" of killing hot numbers.
* ``overdue``    -- periods since last drawn.
* ``repeat``     -- appeared in the previous draw.
* ``left_tail``  -- ranks at the bottom of the current pool.

What the model refuses to claim
-------------------------------
Over 1 809 periods every one of those signals kills numbers that then hit at exactly
chance (see ``MEASURED_SIGNAL_Z``): the killed six average 1.47-1.53 hits against a
1.50 null, and the surviving pool is exactly as good as its width implies. The
best of ten rules reached z = -1.13 with a max-of-10 corrected p of 1.0000.

So the module ships with that number attached. It is useful for exactly one honest
purpose: deciding *which* numbers to drop from a shortlist you have already decided to
narrow (cost control), where any choice is as good as any other. It is not a way to
raise the hit rate, and ``reliability()`` says so in machine-readable form.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

POOL_SIZE = 80
DRAW_SIZE = 20
DEFAULT_KILL = 6
HOT_WINDOW = 60
COLD_WINDOW = 120
P_HIT = DRAW_SIZE / POOL_SIZE

# Measured over 1 809 periods (analysis/a17_kill_rules.py): mean hits of the killed
# six-number set against the 1.50 null, and its z. All ten rules were at chance.
MEASURED_SIGNAL_Z: Mapping[str, float] = {
    "hot_60": 0.29,
    "hot_120": 0.95,
    "cold_60": 0.74,
    "cold_120": -0.36,
    "overdue": 0.72,
    "most_recent": -0.86,
    "freq_high_all": 1.04,
    "freq_low_all": -1.13,
    "cold_in_pool": -0.70,
    "random": -0.88,
}
MEASURED_PERIODS = 1809
MEASURED_BEST = "freq_low_all"
MEASURED_BEST_Z = -1.13
MEASURED_BEST_CORRECTED_P = 1.0

DEFAULT_WEIGHTS: Mapping[str, float] = {
    "hot": 1.0,
    "overdue": 1.0,
    "repeat": 1.0,
    "left_tail": 1.0,
}


@dataclass(frozen=True)
class KillDecision:
    """Numbers to exclude, with the signal breakdown and the honest reliability."""

    numbers: tuple[int, ...]
    scores: Mapping[int, float] = field(default_factory=dict)
    signals: Mapping[int, Mapping[str, float]] = field(default_factory=dict)
    reason: str = ""
    reliability: Mapping[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "numbers": list(self.numbers),
            "scores": {n: round(v, 6) for n, v in self.scores.items()},
            "signals": {n: {k: round(v, 4) for k, v in sig.items()} for n, sig in self.signals.items()},
            "reason": self.reason,
            "reliability": dict(self.reliability),
        }


def scaled(scores: Mapping[int, float]) -> dict[int, float]:
    """Min-max normalise to [0, 1]; a constant map becomes all zeros."""
    if not scores:
        return {}
    low = min(scores.values())
    high = max(scores.values())
    if high - low <= 1e-12:
        return {number: 0.0 for number in scores}
    return {number: (value - low) / (high - low) for number, value in scores.items()}


def signal_map(
    history: Sequence[Sequence[int]],
    *,
    pool: Sequence[int] | None = None,
    hot_window: int = HOT_WINDOW,
    cold_window: int = COLD_WINDOW,
) -> dict[int, dict[str, float]]:
    """Raw per-number signal values; larger always means "more killable"."""
    numbers = list(range(1, POOL_SIZE + 1))
    hot_counts = {number: 0.0 for number in numbers}
    for draw in list(history)[-hot_window:]:
        for number in draw:
            value = int(number)
            if 1 <= value <= POOL_SIZE:
                hot_counts[value] += 1.0
    gap = {number: float(len(history)) for number in numbers}
    for offset, draw in enumerate(reversed(list(history)), start=0):
        for number in draw:
            value = int(number)
            if 1 <= value <= POOL_SIZE:
                gap[value] = min(gap[value], float(offset))
    last = set(int(n) for n in history[-1]) if history else set()
    pool_rank: dict[int, float] = {}
    if pool is not None and len(pool) > 0:
        for position, number in enumerate(pool, start=1):
            pool_rank[int(number)] = float(position) / float(len(pool))

    hot = scaled(hot_counts)
    overdue = scaled(gap)
    out: dict[int, dict[str, float]] = {}
    for number in numbers:
        out[number] = {
            "hot": hot[number],
            "overdue": overdue[number],
            "repeat": 1.0 if number in last else 0.0,
            # numbers near the bottom of the given shortlist are the natural kills
            "left_tail": pool_rank.get(number, 0.0),
        }
    return out


def select_kill(
    history: Sequence[Sequence[int]],
    *,
    pool: Sequence[int] | None = None,
    kill: int = DEFAULT_KILL,
    weights: Mapping[str, float] | None = None,
    kill_only_in_pool: bool = False,
) -> KillDecision:
    """Exclude the ``kill`` most-killable numbers and report the measured reliability."""
    if kill < 1:
        raise ValueError("kill must be >= 1")
    if kill >= POOL_SIZE:
        raise ValueError("kill must leave at least one number")
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    signals = signal_map(history, pool=pool)
    candidates = list(pool) if kill_only_in_pool and pool is not None else list(range(1, POOL_SIZE + 1))
    scores = {
        int(number): sum(weights.get(name, 0.0) * signals[int(number)][name] for name in weights)
        for number in candidates
    }
    ordered = sorted(scores, key=lambda number: (-scores[number], number))
    chosen = tuple(ordered[:kill])
    breakdown = {number: dict(signals[number]) for number in chosen}
    return KillDecision(
        numbers=chosen,
        scores={number: scores[number] for number in chosen},
        signals=breakdown,
        reason=(
            f"excluded {kill} numbers by weighted kill score "
            f"(hot {weights.get('hot', 0):g} / overdue {weights.get('overdue', 0):g} / "
            f"repeat {weights.get('repeat', 0):g} / left_tail {weights.get('left_tail', 0):g})"
        ),
        reliability=reliability(),
    )


def reliability() -> dict[str, object]:
    """The measured truth about kill rules, for any consumer that renders them."""
    return {
        "periods": MEASURED_PERIODS,
        "kill_null_hits": kill_null_hits(DEFAULT_KILL),
        "signal_z": dict(MEASURED_SIGNAL_Z),
        "best_rule": MEASURED_BEST,
        "best_z": MEASURED_BEST_Z,
        "best_corrected_p": MEASURED_BEST_CORRECTED_P,
        "verdict": "no_measurable_kill_edge",
        "note": (
            f"Over {MEASURED_PERIODS} periods every kill rule excludes numbers that then hit at "
            f"chance ({kill_null_hits(DEFAULT_KILL):.2f} hits for {DEFAULT_KILL} numbers). The best "
            f"of ten rules reached z={MEASURED_BEST_Z:+.2f} with a max-of-10 corrected p of "
            f"{MEASURED_BEST_CORRECTED_P:.4f}. Killing is useful for cost control, not for accuracy."
        ),
    }


def kill_null_hits(kill: int) -> float:
    return kill * P_HIT


__all__ = [
    "COLD_WINDOW",
    "DEFAULT_KILL",
    "DEFAULT_WEIGHTS",
    "HOT_WINDOW",
    "KillDecision",
    "MEASURED_SIGNAL_Z",
    "kill_null_hits",
    "reliability",
    "scaled",
    "select_kill",
    "signal_map",
]
