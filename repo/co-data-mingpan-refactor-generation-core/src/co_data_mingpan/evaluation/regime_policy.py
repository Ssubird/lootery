"""Intelligent regime switching: pooled by default, segmented only on evidence.

The design principle
--------------------
Segmented fitting is the *right* answer when the data-generating process actually
changes, and the *wrong* answer when it does not. Audit 05 measured this
directly: on Keno8 every segment length lands below the uniform null (4.84-4.95
vs 5.00), because a short segment's frequency estimate is dominated by sampling
error and ranking on it selects the numbers that got lucky (winner's curse).
Shrinking toward uniform is what pays when nothing has changed.

So the switch must be driven by **detected non-stationarity**, never by a clock.
This module supplies that decision and, crucially, ties the shrinkage to it:

* ``pooled`` (no evidence of change) -> use the validated default window and
  shrink hard toward the maximum-entropy null. ``shrinkage≈0`` is correct here:
  there is no signal, so any deviation costs Brier.
* ``segmented`` (a change is detected) -> fit on the post-change segment and
  **do not shrink**, because now there is something real to follow.

Two independent tests must both agree before switching, and the second one is the
subject that matters: not "is the recent window unusual" (it always is, by
chance) but "is the recent window draw distribution different from the pooled
one, beyond what sampling noise explains".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

POOL_SIZE = 80
DRAW_SIZE = 20
NULL_PROBABILITY = DRAW_SIZE / POOL_SIZE
# A regime change must be this unlikely under the no-change null before we switch.
DEFAULT_ALPHA = 1e-3
# Below this many periods a "segment" is too short to estimate anything.
MIN_SEGMENT_PERIODS = 40
# Corroboration threshold on the Bayesian bias factor (log10) for the recent window.
DEFAULT_BIAS_LOG10_BF = 2.0


@dataclass(frozen=True)
class RegimeDecision:
    """What the pipeline should do for the next draw, and why."""

    mode: str                      # "pooled" | "segmented"
    window: int | None             # periods to fit on; None = all history
    shrinkage: float               # blend toward uniform; 0 = trust the fit
    change_p_value: float
    bias_log10_bf: float
    recent_periods: int
    reason: str

    @property
    def segmented(self) -> bool:
        return self.mode == "segmented"

    def as_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "window": self.window,
            "shrinkage": round(self.shrinkage, 4),
            "change_p_value": round(self.change_p_value, 9),
            "bias_log10_bf": round(self.bias_log10_bf, 4),
            "recent_periods": self.recent_periods,
            "reason": self.reason,
        }


def counts_from_draws(draws: Sequence[Sequence[int]]) -> np.ndarray:
    counts = np.zeros(POOL_SIZE, dtype=np.float64)
    for draw in draws:
        for number in draw:
            value = int(number)
            if not 1 <= value <= POOL_SIZE:
                raise ValueError(f"number out of range: {number}")
            counts[value - 1] += 1.0
    return counts


def two_sample_p_value(recent: np.ndarray, baseline: np.ndarray) -> float:
    """Chi-square homogeneity test between the recent window and the pooled history.

    Compares per-number *rates*, so unequal window lengths are fine. This is the
    question that matters: did the draw distribution move?
    """
    if baseline.sum() <= 0 or recent.sum() <= 0:
        return 1.0
    n_base = baseline.sum() / DRAW_SIZE
    n_recent = recent.sum() / DRAW_SIZE
    base_rate = (baseline + 0.5) / (n_base + 0.5 / DRAW_SIZE)
    p_base = np.clip(base_rate, 1e-9, 1 - 1e-9)
    expected_recent = p_base * n_recent
    expected_base = p_base * n_base
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(
            recent > 0, (recent - expected_recent) ** 2 / np.maximum(expected_recent, 1e-9), 0.0
        ) + np.where(
            baseline > 0, (baseline - expected_base) ** 2 / np.maximum(expected_base, 1e-9), 0.0
        )
    chi2 = float(term.sum())
    return chi_square_sf(chi2, POOL_SIZE - 1)


def chi_square_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution (regularized incomplete gamma)."""
    if x <= 0:
        return 1.0
    a = df / 2.0
    z = x / 2.0
    if z < a + 1.0:
        term = 1.0 / a
        total = term
        n = 0
        while True:
            n += 1
            term *= z / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15 or n > 10000:
                break
        lower = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - lower))
    tiny = 1e-300
    b = z + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return max(0.0, min(1.0, math.exp(-z + a * math.log(z) - math.lgamma(a)) * h))


def estimate_regime(
    draws: Sequence[Sequence[int]],
    *,
    recent_window: int = 120,
    alpha: float = DEFAULT_ALPHA,
    bias_log10_bf_threshold: float = DEFAULT_BIAS_LOG10_BF,
    min_segment_periods: int = MIN_SEGMENT_PERIODS,
) -> RegimeDecision:
    """Decide pooled vs segmented for the next draw.

    Switches only when BOTH tests fire: the recent window differs from the pooled
    history at ``alpha``, AND the recent window is itself non-uniform with a
    decisive Bayes factor. Requiring both is what stops a chance fluctuation from
    triggering a switch (audit 05: every naive window loses to the null).
    """
    if recent_window < min_segment_periods:
        raise ValueError(f"recent_window must be >= {min_segment_periods}")
    if not draws:
        raise ValueError("at least one draw is required")
    if len(draws) <= recent_window:
        return RegimeDecision(
            mode="pooled",
            window=None,
            shrinkage=0.0,
            change_p_value=1.0,
            bias_log10_bf=0.0,
            recent_periods=len(draws),
            reason="history shorter than one recent window; nothing to compare",
        )

    recent_draws = draws[-recent_window:]
    baseline_draws = draws[:-recent_window]
    recent = counts_from_draws(recent_draws)
    baseline = counts_from_draws(baseline_draws)

    p_value = two_sample_p_value(recent, baseline)

    from co_data_mingpan.models.keno_bias_posterior import fit_from_draws

    posterior = fit_from_draws(recent_draws)
    bias_bf = posterior.log10_bayes_factor_uniform()

    if p_value > alpha:
        return RegimeDecision(
            mode="pooled",
            window=None,
            shrinkage=0.0,
            change_p_value=p_value,
            bias_log10_bf=bias_bf,
            recent_periods=recent_window,
            reason=(
                f"recent {recent_window} periods are indistinguishable from history "
                f"(p={p_value:.4g} > {alpha:g}); shrink to null"
            ),
        )
    if bias_bf < bias_log10_bf_threshold:
        return RegimeDecision(
            mode="pooled",
            window=None,
            shrinkage=0.0,
            change_p_value=p_value,
            bias_log10_bf=bias_bf,
            recent_periods=recent_window,
            reason=(
                "recent window differs from history but is not itself non-uniform "
                f"(log10 BF={bias_bf:.2f} < {bias_log10_bf_threshold}); consistent with noise"
            ),
        )
    return RegimeDecision(
        mode="segmented",
        window=recent_window,
        shrinkage=1.0,
        change_p_value=p_value,
        bias_log10_bf=bias_bf,
        recent_periods=recent_window,
        reason=(
            f"regime change detected: p={p_value:.4g} <= {alpha:g} and recent window is "
            f"non-uniform (log10 BF={bias_bf:.2f}); fit on the post-change segment"
        ),
    )


def fit_probabilities(
    draws: Sequence[Sequence[int]],
    decision: RegimeDecision,
    *,
    prior_concentration: float = 15.0,
) -> np.ndarray:
    """Per-number probabilities under the decided regime.

    ``pooled`` keeps every settled draw as evidence and then blends to the null by
    ``shrinkage``; ``segmented`` keeps only the post-change window and does not
    blend. Both return a vector summing to ``DRAW_SIZE``.
    """
    if decision.segmented:
        if decision.window is None:
            raise ValueError("segmented decision requires a window")
        used = list(draws)[-decision.window :]
    else:
        used = list(draws)
    counts = counts_from_draws(used)
    alpha = counts + float(prior_concentration)
    fitted = DRAW_SIZE * alpha / alpha.sum()
    weight = float(decision.shrinkage)
    return (1.0 - weight) * NULL_PROBABILITY + weight * fitted


__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_BIAS_LOG10_BF",
    "MIN_SEGMENT_PERIODS",
    "NULL_PROBABILITY",
    "RegimeDecision",
    "chi_square_sf",
    "counts_from_draws",
    "estimate_regime",
    "fit_probabilities",
    "two_sample_p_value",
]
