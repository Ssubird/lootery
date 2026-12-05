"""Conjugate Bayesian model for Keno8 per-number draw probabilities.

Why this architecture instead of a sequence model
-------------------------------------------------
A Keno8 draw is, to everything measurable in 2 102 periods, an i.i.d. uniform
20-of-80 sample (see the audit: pair-correlation mean −1/79 exactly, overlap
z = −0.05, chi-square p = 0.97). For that target a transformer is *unidentifiable*:
its 0.85 M parameters have no signal to fit, so they fit noise, and its output is
only as good as the shrinkage applied afterwards.

The right estimator for "which number is more likely" is the conjugate one. Model
each number's share of the 20 slots with a Dirichlet prior:

    s ~ Dirichlet(alpha_0 * 1_80)          p_i = 20 * s_i ,  sum_i p_i = 20

The posterior is Dirichlet(c + alpha_0), which gives three things a neural net
cannot give on this data:

1. **Shrinkage for free.** With no bias the posterior mean collapses to exactly
   0.25; with real bias it moves by the amount the data supports. There is no
   hyperparameter to tune and nothing to overfit.
2. **Exact uncertainty.** Credible intervals are closed-form, so "we cannot tell
   these numbers apart" is a statement with a number attached.
3. **A Bayes factor for the only question that matters.** If the physical draw is
   biased at all, this detects it; if it is not, ``log10_bayes_factor_uniform``
   says how strongly the data prefer uniformity. That single number replaces every
   "is there an edge?" backtest in this repository.

The model deliberately cannot produce a positive-EV betting strategy. Fixed-odds
Keno8 pays 57.5 %, so a bias would have to reach +1.7pp..+18.5pp of per-number
probability to break even (``evaluation.keno8_math.break_even_per_number_probability``),
and the posterior credible interval on 2 102 draws is far narrower than that.
What it *can* do is answer the question honestly and cheaply.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

POOL_SIZE = 80
DRAW_SIZE = 20
NULL_SHARE = 1.0 / POOL_SIZE
# Prior on the alternative is pinned to a *physical* bias scale rather than left at
# Dirichlet(1). Dirichlet(1) is so diffuse over an 80-simplex that the Bayes factor
# is dominated by the prior's dimensionality penalty (Lindley's paradox) and reports
# ~1e-80000 for any near-uniform data -- a prior artefact, not evidence. 1pp per
# number is the scale at which bias would start to matter: the cheapest play type
# breaks even at +1.7pp and the most expensive at +18.5pp.
DEFAULT_EFFECT_SCALE = 0.01
EFFECT_SCALE_SENSITIVITY = (0.005, 0.01, 0.02, 0.05)
# Quantile multipliers for a normal approximation to the Dirichlet marginal.
# The Dirichlet marginal is Beta, which is close to normal at this concentration.
_CREDIBLE_Z = {0.80: 1.281552, 0.90: 1.644854, 0.95: 1.959964, 0.99: 2.575829}


def prior_concentration_for_scale(effect_scale: float) -> float:
    """Dirichlet concentration whose prior sd of p_i equals ``effect_scale``.

    For Dirichlet(a * 1_N) the marginal share has variance
    (1/N)(1 - 1/N)/(A + 1) with A = N*a, and p_i = DRAW_SIZE * s_i, so

        sd(p_i)^2 = DRAW_SIZE^2 * (N - 1) / (N^2 * (A + 1))

    Solving for the total concentration and dividing by N gives the per-number
    pseudo-count. At the default 1pp scale this is a ~617 pseudo-count prior, which
    is informative about the *scale* of plausible bias while staying worth <2 % of
    2 100 draws of real evidence.
    """
    scale = float(effect_scale)
    if scale <= 0:
        raise ValueError("effect_scale must be positive")
    total = DRAW_SIZE * DRAW_SIZE * (POOL_SIZE - 1) / (POOL_SIZE * POOL_SIZE * scale * scale)
    return max(1e-6, total / POOL_SIZE)


@dataclass(frozen=True)
class KenoBiasPosterior:
    """Posterior over per-number inclusion probabilities, summing to DRAW_SIZE."""

    hit_counts: tuple[int, ...]
    n_periods: int
    prior_concentration: float = prior_concentration_for_scale(DEFAULT_EFFECT_SCALE)

    def __post_init__(self) -> None:
        if len(self.hit_counts) != POOL_SIZE:
            raise ValueError(f"expected {POOL_SIZE} hit counts, got {len(self.hit_counts)}")
        if self.n_periods < 0:
            raise ValueError("n_periods must be non-negative")
        if any(int(c) < 0 for c in self.hit_counts):
            raise ValueError("hit counts must be non-negative")
        if int(sum(self.hit_counts)) > int(self.n_periods) * DRAW_SIZE:
            raise ValueError("hit counts exceed n_periods * draw_size")
        if self.prior_concentration <= 0:
            raise ValueError("prior_concentration must be positive")

    # -- posterior moments -------------------------------------------------

    @property
    def posterior_alpha(self) -> np.ndarray:
        return np.asarray(self.hit_counts, dtype=np.float64) + float(self.prior_concentration)

    @property
    def total_alpha(self) -> float:
        return float(self.posterior_alpha.sum())

    def probabilities(self) -> np.ndarray:
        """Posterior mean inclusion probability per number; always sums to 20."""
        alpha = self.posterior_alpha
        return DRAW_SIZE * alpha / self.total_alpha

    def standard_errors(self) -> np.ndarray:
        """Posterior sd of each inclusion probability."""
        alpha = self.posterior_alpha
        total = self.total_alpha
        variance_share = alpha * (total - alpha) / (total * total * (total + 1.0))
        return DRAW_SIZE * np.sqrt(variance_share)

    def credible_interval(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        """Normal-approximation credible band for each inclusion probability."""
        if level not in _CREDIBLE_Z:
            raise ValueError(f"supported levels: {sorted(_CREDIBLE_Z)}")
        z = _CREDIBLE_Z[level]
        mean = self.probabilities()
        se = self.standard_errors()
        return np.clip(mean - z * se, 0.0, 1.0), np.clip(mean + z * se, 0.0, 1.0)

    def total_mass_deviation(self) -> float:
        """Largest |posterior mean − 0.25| across numbers, in probability points."""
        return float(np.max(np.abs(self.probabilities() - DRAW_SIZE / POOL_SIZE)))

    # -- evidence ----------------------------------------------------------

    def log10_bayes_factor_uniform(self) -> float:
        """log10 BF(H1: Dirichlet bias / H0: all shares equal 1/80).

        Both hypotheses are simple enough for closed-form marginal likelihoods, so
        this is exact rather than approximated:

        * H1: Dirichlet-multinomial, P(c) = Γ(A0)/Γ(A0+20n) · Π Γ(α0+c_i)/Γ(α0)
        * H0: multinomial at 1/80, P(c) = (20n)!/Πc_i! · 80^(−20n)

        Positive favours bias, negative favours uniformity. With a uniform prior on
        the two hypotheses, ``posterior_probability_of_bias`` is BF/(1+BF).
        """
        counts = np.asarray(self.hit_counts, dtype=np.float64)
        n_trials = float(self.n_periods) * DRAW_SIZE
        if n_trials <= 0:
            return 0.0
        alpha_0 = float(self.prior_concentration)
        a0_total = POOL_SIZE * alpha_0
        # log P(c|H1) = log n! - Σ log c_i!                      (multinomial coefficient)
        #             + log Γ(A0) - log Γ(A0+n)                  (Dirichlet normaliser)
        #             + Σ [log Γ(α0+c_i) - log Γ(α0)]
        # log P(c|H0) = log n! - Σ log c_i! - n log 80
        # The multinomial coefficient is identical under both, so it cancels and is
        # deliberately omitted here. Keeping it in only one branch (the earlier bug)
        # penalised H1 by the full combinatorial multiplicity and produced a spurious
        # -80 000 log10 Bayes factor that no prior choice could move.
        log_bf_nats = (
            math.lgamma(a0_total)
            - math.lgamma(a0_total + n_trials)
            + float(np.sum(_lgamma(alpha_0 + counts) - math.lgamma(alpha_0)))
            + n_trials * math.log(POOL_SIZE)
        )
        return log_bf_nats / math.log(10.0)

    def posterior_probability_of_bias(self) -> float:
        """P(bias | data) under equal prior odds on H0 and H1."""
        bf = 10.0 ** self.log10_bayes_factor_uniform()
        if not math.isfinite(bf):
            return 1.0 if bf > 1 else 0.0
        return bf / (1.0 + bf)

    def is_biased(self, threshold: float = 0.95) -> bool:
        return self.posterior_probability_of_bias() >= float(threshold)

    def resolution_pp(self, *, decisive_log10_bf: float = 1.0) -> float | None:
        """Smallest single-number excess (in probability points) this model can convict.

        A Bayes factor is only as strong as the effect size it can rule in, and this
        posterior shrinks toward the prior, so a monitor without a stated resolution
        invites the wrong reading ("no bias detected" is not "no bias of any size").
        Bisects the single-number excess needed for log10 BF >= 1 (BF = 10).

        Compare with ``keno8_math.break_even_per_number_probability``: if the
        resolution is coarser than a play type's break-even edge, this model cannot
        certify that play type as unbiased and the model-based top-k test must be
        used instead.
        """
        base = self.n_periods * DRAW_SIZE
        if base <= 0:
            return None
        per = base // POOL_SIZE
        centre = DRAW_SIZE / POOL_SIZE

        def bf_at(excess: int) -> float:
            counts = [per] * POOL_SIZE
            counts[0] = per + int(excess)
            remainder = base - counts[0]
            other = remainder // (POOL_SIZE - 1)
            extra = remainder - other * (POOL_SIZE - 1)
            for i in range(1, POOL_SIZE):
                counts[i] = other + (1 if i <= extra else 0)
            twin = KenoBiasPosterior(
                hit_counts=tuple(counts),
                n_periods=self.n_periods,
                prior_concentration=self.prior_concentration,
            )
            return twin.log10_bayes_factor_uniform()

        lo, hi = 0, base // 4  # a quarter of all hits is far past any physical bias
        if bf_at(hi) < decisive_log10_bf:
            return None
        for _ in range(40):
            mid = (lo + hi) // 2
            if bf_at(mid) >= decisive_log10_bf:
                hi = mid
            else:
                lo = mid
        return round((per + hi) / self.n_periods - centre, 6)

    def bayes_factor_sensitivity(
        self,
        scales: Sequence[float] = EFFECT_SCALE_SENSITIVITY,
    ) -> dict[str, float]:
        """log10 BF at several alternative-prior scales, to expose prior dependence.

        A single Bayes factor hides how much of it is prior. Reporting the curve
        makes the dependence explicit: if every scale still favours uniformity, the
        conclusion is not an artefact of the chosen effect size.
        """
        curve: dict[str, float] = {}
        for scale in scales:
            alpha = prior_concentration_for_scale(float(scale))
            twin = KenoBiasPosterior(
                hit_counts=self.hit_counts,
                n_periods=self.n_periods,
                prior_concentration=alpha,
            )
            curve[f"{float(scale):g}"] = round(twin.log10_bayes_factor_uniform(), 6)
        return curve

    def chi_square_uniformity(self) -> dict[str, float]:
        """Prior-free uniformity test, reported alongside the Bayes factor."""
        counts = np.asarray(self.hit_counts, dtype=np.float64)
        total = float(counts.sum())
        if total <= 0:
            return {"chi2": 0.0, "df": POOL_SIZE - 1, "p_value": 1.0}
        expected = total / POOL_SIZE
        chi2 = float(((counts - expected) ** 2 / expected).sum())
        df = POOL_SIZE - 1
        return {"chi2": round(chi2, 6), "df": df, "p_value": round(_chi2_sf(chi2, df), 9)}

    def as_dict(self) -> dict[str, object]:
        lower, upper = self.credible_interval(0.95)
        mean = self.probabilities()
        centre = DRAW_SIZE / POOL_SIZE
        log_bf = self.log10_bayes_factor_uniform()
        return {
            "n_periods": self.n_periods,
            "prior_concentration": round(self.prior_concentration, 6),
            "draws_observed": int(sum(self.hit_counts)),
            "posterior_mean_min": round(float(mean.min()), 6),
            "posterior_mean_max": round(float(mean.max()), 6),
            "null_probability": round(centre, 6),
            "max_abs_deviation": round(self.total_mass_deviation(), 6),
            "ci95_min": round(float(lower.min()), 6),
            "ci95_max": round(float(upper.max()), 6),
            "log10_bayes_factor_uniform": round(log_bf, 6),
            "bayes_factor_sensitivity": self.bayes_factor_sensitivity(),
            "chi_square_uniformity": self.chi_square_uniformity(),
            # percentage points, e.g. 12.07 means a +12.07pp single-number excess is
            # the smallest this monitor can convict.
            "resolution_pp": (
                None if self.resolution_pp() is None else round(self.resolution_pp() * 100, 4)
            ),
            "posterior_probability_of_bias": round(self.posterior_probability_of_bias(), 9),
            "verdict": "biased" if self.is_biased() else "consistent_with_uniform",
        }


def fit(
    hit_counts: Sequence[int],
    n_periods: int,
    *,
    effect_scale: float | None = DEFAULT_EFFECT_SCALE,
    prior_concentration: float | None = None,
) -> KenoBiasPosterior:
    """Fit from raw per-number counts.

    Pass ``effect_scale`` (default 1pp per number) to pin the alternative-hypothesis
    prior to a physically meaningful bias magnitude, or ``prior_concentration`` for
    an explicit Dirichlet pseudo-count.
    """
    if prior_concentration is None:
        prior_concentration = prior_concentration_for_scale(
            DEFAULT_EFFECT_SCALE if effect_scale is None else effect_scale
        )
    return KenoBiasPosterior(
        hit_counts=tuple(int(c) for c in hit_counts),
        n_periods=int(n_periods),
        prior_concentration=float(prior_concentration),
    )


def fit_from_draws(
    draws: Sequence[Sequence[int]],
    *,
    effect_scale: float | None = DEFAULT_EFFECT_SCALE,
    prior_concentration: float | None = None,
) -> KenoBiasPosterior:
    """Fit from a sequence of draws (each an iterable of 1..80)."""
    counts = [0] * POOL_SIZE
    for draw in draws:
        for number in draw:
            value = int(number)
            if not 1 <= value <= POOL_SIZE:
                raise ValueError(f"number out of range: {number}")
            counts[value - 1] += 1
    return fit(
        counts,
        len(draws),
        effect_scale=effect_scale,
        prior_concentration=prior_concentration,
    )


def detection_power(n_periods: int) -> dict[str, float]:
    """How much bias this many draws could resolve, for reference in reports."""
    from co_data_mingpan.evaluation.keno8_math import minimum_detectable_shift

    posterior_se = (DRAW_SIZE / POOL_SIZE) * math.sqrt(
        (1.0 / POOL_SIZE) * (1.0 - 1.0 / POOL_SIZE) / max(1, n_periods)
    )
    return {
        "n_periods": int(n_periods),
        "posterior_se_per_number": round(posterior_se, 8),
        "minimum_detectable_shift": round(minimum_detectable_shift(n_periods), 6),
    }


def _lgamma(values: np.ndarray) -> np.ndarray:
    return np.vectorize(math.lgamma, otypes=[float])(values)


def _chi2_sf(x: float, df: int) -> float:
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


__all__ = [
    "DEFAULT_EFFECT_SCALE",
    "DRAW_SIZE",
    "EFFECT_SCALE_SENSITIVITY",
    "KenoBiasPosterior",
    "POOL_SIZE",
    "detection_power",
    "fit",
    "fit_from_draws",
    "prior_concentration_for_scale",
]
