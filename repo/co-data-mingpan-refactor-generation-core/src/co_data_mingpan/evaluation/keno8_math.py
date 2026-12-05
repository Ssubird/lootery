"""Exact Keno8 probability and payout mathematics — the reference null.

Why this module exists
----------------------
Every accuracy claim in this repository is ultimately a comparison against
"what a random ticket would do".  That comparison was implemented in several
places with three different mistakes:

1. **Wrong denominator.** A *portfolio* of K tickets was compared against a
   *single* ticket's odds.  One 选五 ticket has P(>=4 hits) = 1.2737%; ten of
   them have P(at least one) = 12.03%.  Reporting 6.25% as a lift over 1.27%
   (or over the erroneous 0.4% quoted in the docs) inflates a ~1.0x result
   into a "4.9x-15.6x edge".
2. **Max over tickets.** ``best_hits = max(...)`` over a swap family of up to
   20 correlated tickets is a different statistic from "the ticket we bought".
   With zero skill its expectation is ~2.31 for a 20-ticket family, and its
   tail produces ~2 "hit5" periods per 240 by chance alone.
3. **Three payout tables.** ``evaluation/roi.py`` used the official tiers but
   zeroed 选九中九; ``holdout/replay.py`` used 25/500/25000; the project manual
   used 25/500/50000.  Those disagree by up to 25x and imply RTPs of 1213%
   instead of 57.5%, so ROIs from different modules were never comparable.

This module is the single source of truth: the validated prize table, the exact
hit law, the exact null for a portfolio of any size, and the edge that would be
required to break even.  It is pure arithmetic, has no data dependency, and
self-validates against the published 57.5% payout ratio.

The self-validation is the point.  The ten play types are *independently*
designed to return ~57.5% of stake, so a table containing a single wrong tier
cannot reproduce 57.5% on all ten at once.  ``validate_prize_table()`` asserts
exactly that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import comb, log, sqrt
from typing import Mapping, Sequence

POOL_SIZE = 80
DRAW_SIZE = 20
BASE_STAKE = 2.0
# 官方: 当期奖金 = 销售额 57.5% (彩票奖金 58% 中的 57.5%，另 0.5% 为调节基金)
PUBLISHED_PAYOUT_RATIO = 0.575
# 单一奖级容差: 各玩法独立设计，实测区间 55.6%..58.0%
RTP_TOLERANCE = 0.03

# ---------------------------------------------------------------------------
# Prize table (中福彩 快乐8, 2025-12-30 rules).  Single bet = 2 yuan.
# Only 选十中十 is a floating, shared, 500万-capped tier.  Every other tier in
# every other play type is fixed -- including 选九中九, which ``evaluation/roi.py``
# wrongly zeroed as "floating", understating 选九 RTP by 10.86 percentage points.
# ---------------------------------------------------------------------------
OFFICIAL_PRIZES: Mapping[int, Mapping[int, float]] = {
    1: {1: 4.6},
    2: {2: 19.0},
    3: {3: 53.0, 2: 3.0},
    4: {4: 100.0, 3: 5.0, 2: 3.0},
    5: {5: 1000.0, 4: 21.0, 3: 3.0},
    6: {6: 2880.0, 5: 30.0, 4: 10.0, 3: 3.0},
    7: {7: 8500.0, 6: 288.0, 5: 28.0, 4: 4.0, 0: 2.0},
    8: {8: 50000.0, 7: 800.0, 6: 88.0, 5: 10.0, 4: 3.0, 0: 2.0},
    9: {9: 300000.0, 8: 2000.0, 7: 200.0, 6: 20.0, 5: 5.0, 4: 3.0, 0: 2.0},
    10: {10: 5_000_000.0, 9: 8000.0, 8: 800.0, 7: 80.0, 6: 5.0, 5: 3.0, 0: 2.0},
}
# Tiers whose payout is shared among winners / capped rather than guaranteed.
FLOATING_TIERS: Mapping[int, frozenset[int]] = {10: frozenset({10})}
PLAY_SIZES: tuple[int, ...] = tuple(sorted(OFFICIAL_PRIZES))


@dataclass(frozen=True)
class PortfolioNull:
    """Null distribution for "at least one of K tickets reaches ``threshold``".

    ``ticket_count`` tickets are treated as independent, which is the correct
    reference when the portfolio is chosen without information.  When tickets
    deliberately overlap (a swap family), the true null is *lower* than this,
    so this is the conservative (anti-edge) reference: beating it is harder.
    """

    pick: int
    ticket_count: int
    threshold: int
    single_ticket_probability: float
    any_ticket_probability: float
    expected_best_hits: float
    expected_hits: float

    def lift(self, observed_rate: float) -> float:
        if self.any_ticket_probability <= 0.0:
            raise ValueError("null probability is zero; lift is undefined")
        return float(observed_rate) / self.any_ticket_probability

    def z_score(self, observed_rate: float, n_periods: int) -> float:
        """Binomial z of an observed per-period rate against this null."""
        if n_periods <= 0:
            raise ValueError("n_periods must be positive")
        p = self.any_ticket_probability
        if p <= 0.0 or p >= 1.0:
            raise ValueError("null probability must be strictly inside (0, 1)")
        se = sqrt(p * (1.0 - p) / float(n_periods))
        return (float(observed_rate) - p) / se

    def as_dict(self) -> dict[str, float | int]:
        return {
            "pick": self.pick,
            "ticket_count": self.ticket_count,
            "threshold": self.threshold,
            "single_ticket_probability": round(self.single_ticket_probability, 9),
            "any_ticket_probability": round(self.any_ticket_probability, 9),
            "expected_hits": round(self.expected_hits, 6),
            "expected_best_hits": round(self.expected_best_hits, 6),
        }


def hit_probabilities(pick: int) -> tuple[float, ...]:
    """Exact P(h of the ticket's ``pick`` numbers are among the 20 drawn)."""
    _require_pick(pick)
    denom = comb(POOL_SIZE, pick)
    return tuple(
        comb(DRAW_SIZE, h) * comb(POOL_SIZE - DRAW_SIZE, pick - h) / denom
        for h in range(0, pick + 1)
    )


def prize_for_hits(pick: int, hits: int) -> float:
    """Payout in yuan for a single ``pick``-play ticket hitting ``hits`` numbers."""
    return float(OFFICIAL_PRIZES[pick].get(int(hits), 0.0))


def expected_hits(pick: int) -> float:
    """E[hits] for one ticket: always pick * 20 / 80 = pick / 4."""
    _require_pick(pick)
    return pick * DRAW_SIZE / POOL_SIZE


def hits_variance(pick: int) -> float:
    """Var[hits]: hypergeometric variance pick * (K/N)(1-K/N) * (N-pick)/(N-1)."""
    _require_pick(pick)
    p = DRAW_SIZE / POOL_SIZE
    return pick * p * (1.0 - p) * (POOL_SIZE - pick) / (POOL_SIZE - 1)


def return_to_player(pick: int, *, prizes: Mapping[int, float] | None = None) -> float:
    """Exact RTP for one ticket of this play type."""
    table = OFFICIAL_PRIZES[pick] if prizes is None else prizes
    pmf = hit_probabilities(pick)
    ev = sum(prob * float(table.get(h, 0.0)) for h, prob in enumerate(pmf))
    return ev / BASE_STAKE


def prize_table_without_floating(pick: int) -> dict[int, float]:
    """Conservative ROI lower bound: floating tiers counted as zero."""
    table = dict(OFFICIAL_PRIZES[pick])
    for tier in FLOATING_TIERS.get(pick, frozenset()):
        table[tier] = 0.0
    return table


def return_to_player_lower_bound(pick: int) -> float:
    """RTP with every floating tier zeroed -- a genuine lower bound on payout."""
    return return_to_player(pick, prizes=prize_table_without_floating(pick))


def at_least_one_probability(threshold: int, pick: int, ticket_count: int) -> float:
    """P(at least one of ``ticket_count`` independent tickets reaches ``threshold``)."""
    _require_pick(pick)
    if ticket_count < 1:
        raise ValueError("ticket_count must be >= 1")
    if threshold < 0:
        raise ValueError("threshold must be >= 0")
    pmf = hit_probabilities(pick)
    single = sum(pmf[threshold:]) if threshold <= pick else 0.0
    single = min(1.0, max(0.0, single))
    return 1.0 - (1.0 - single) ** int(ticket_count)


def expected_best_hits(pick: int, ticket_count: int) -> float:
    """E[max hits] over ``ticket_count`` independent tickets, exactly.

    Uses E[max] = sum_{h>=1} P(max >= h) with P(max >= h) = 1 - F(h-1)^K.
    Exact for independent tickets and a strict *upper* bound for correlated
    (overlapping) ones -- so it never flatters a real portfolio.
    """
    _require_pick(pick)
    if ticket_count < 1:
        raise ValueError("ticket_count must be >= 1")
    pmf = hit_probabilities(pick)
    cdf = 0.0
    total = 0.0
    for h in range(1, pick + 1):
        cdf += pmf[h - 1]
        total += 1.0 - cdf ** int(ticket_count)
    return total


def portfolio_null(threshold: int, pick: int, ticket_count: int) -> PortfolioNull:
    """The comparison a backtest must use for a K-ticket portfolio."""
    pmf = hit_probabilities(pick)
    single = sum(pmf[threshold:]) if threshold <= pick else 0.0
    single = min(1.0, max(0.0, single))
    return PortfolioNull(
        pick=pick,
        ticket_count=int(ticket_count),
        threshold=int(threshold),
        single_ticket_probability=single,
        any_ticket_probability=1.0 - (1.0 - single) ** int(ticket_count),
        expected_best_hits=expected_best_hits(pick, ticket_count),
        expected_hits=expected_hits(pick) * int(ticket_count),
    )


# ---------------------------------------------------------------------------
# Break-even and detectability: how much edge would actually be needed
# ---------------------------------------------------------------------------

def tilted_hit_probabilities(pick: int, omega: float) -> tuple[float, ...]:
    """Fisher's non-central hypergeometric: the drawn set is weighted by ``omega``.

    A model that genuinely ranks numbers is equivalent to a tilted draw in which
    its ``pick`` numbers carry odds multiplier ``omega``.  ``omega == 1`` is the
    null.  This is the unique law that keeps exactly 20 numbers drawn while
    raising the picked numbers' marginal probability.
    """
    _require_pick(pick)
    if omega <= 0.0:
        raise ValueError("omega must be positive")
    weights = [
        comb(pick, h) * comb(POOL_SIZE - pick, DRAW_SIZE - h) * (omega**h)
        for h in range(0, pick + 1)
    ]
    total = sum(weights)
    return tuple(w / total for w in weights)


def break_even_odds(pick: int, *, prizes: Mapping[int, float] | None = None) -> float | None:
    """Odds multiplier ``omega`` at which this play type breaks even, else None."""
    _require_pick(pick)
    table = OFFICIAL_PRIZES[pick] if prizes is None else prizes

    def rtp(omega: float) -> float:
        pmf = tilted_hit_probabilities(pick, omega)
        return sum(p * float(table.get(h, 0.0)) for h, p in enumerate(pmf)) / BASE_STAKE

    if rtp(1.0) >= 1.0:
        return 1.0
    if rtp(1e6) < 1.0:
        return None
    lo, hi = 1.0, 1e6
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if rtp(mid) >= 1.0:
            hi = mid
        else:
            lo = mid
        if hi / lo < 1.0 + 1e-12:
            break
    return math.sqrt(lo * hi)


def break_even_per_number_probability(pick: int) -> float | None:
    """Per-number inclusion probability the model would have to achieve."""
    omega = break_even_odds(pick)
    if omega is None:
        return None
    pmf = tilted_hit_probabilities(pick, omega)
    return sum(h * p for h, p in enumerate(pmf)) / pick


def minimum_detectable_shift(
    n_draws: int,
    *,
    family_size: int = POOL_SIZE,
    alpha_family: float = 1e-4,
    power: float = 0.8,
    baseline: float = DRAW_SIZE / POOL_SIZE,
) -> float:
    """Smallest per-number probability shift provable with ``n_draws`` draws.

    Two-sided z test with a Bonferroni family-wise alpha over ``family_size``
    numbers.  Any claimed edge below this number cannot be confirmed by this
    dataset at all, which is the honest bar for "we improved accuracy".
    """
    if n_draws < 2:
        raise ValueError("n_draws must be >= 2")
    z_alpha = _probit(1.0 - alpha_family / 2.0 / family_size)
    z_power = _probit(power)
    lo, hi = 1e-9, 1.0 - baseline - 1e-9
    for _ in range(200):
        mid = (lo + hi) / 2.0
        p1 = baseline + mid
        num = z_alpha * sqrt(baseline * (1 - baseline)) + z_power * sqrt(p1 * (1 - p1))
        if (num / mid) ** 2 <= n_draws:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2.0


def draws_needed_for_shift(shift: float, *, baseline: float = DRAW_SIZE / POOL_SIZE,
                           family_size: int = POOL_SIZE, alpha_family: float = 1e-4,
                           power: float = 0.8) -> int:
    """Draws required to detect a given per-number probability shift."""
    if shift <= 0:
        return 0
    z_alpha = _probit(1.0 - alpha_family / 2.0 / family_size)
    z_power = _probit(power)
    p1 = min(0.999, baseline + shift)
    num = z_alpha * sqrt(baseline * (1 - baseline)) + z_power * sqrt(p1 * (1 - p1))
    return int(math.ceil((num / shift) ** 2))


# ---------------------------------------------------------------------------
# Self-validation
# ---------------------------------------------------------------------------

def validate_prize_table() -> dict[str, object]:
    """Assert the table reproduces the published payout ratio on every play type.

    This is the regression guard that would have caught the 选九中九 = 0 error and
    the 25/500/25000 replay table: both produce RTPs far outside 57.5% +/- 3pp.
    """
    rows: dict[int, dict[str, float]] = {}
    offenders: list[int] = []
    for pick in PLAY_SIZES:
        rtp = return_to_player(pick)
        lower = return_to_player_lower_bound(pick)
        rows[pick] = {"rtp": round(rtp, 6), "rtp_lower_bound": round(lower, 6)}
        if abs(rtp - PUBLISHED_PAYOUT_RATIO) > RTP_TOLERANCE:
            offenders.append(pick)
    if offenders:
        raise ValueError(
            "prize table fails the 57.5% payout check for play types "
            f"{offenders}: {rows}"
        )
    return {
        "published_ratio": PUBLISHED_PAYOUT_RATIO,
        "tolerance": RTP_TOLERANCE,
        "plays": rows,
        "validated": True,
    }


def audit_payload() -> dict[str, object]:
    """Everything a backtest should quote alongside an observed hit rate."""
    plays = {}
    for pick in PLAY_SIZES:
        omega = break_even_odds(pick)
        q = break_even_per_number_probability(pick)
        plays[pick] = {
            "rtp": round(return_to_player(pick), 6),
            "rtp_lower_bound": round(return_to_player_lower_bound(pick), 6),
            "expected_hits_single_ticket": round(expected_hits(pick), 6),
            "p_hit_top": round(hit_probabilities(pick)[pick], 9),
            "break_even_odds": None if omega is None else round(omega, 6),
            "break_even_per_number_probability": None if q is None else round(q, 6),
        }
    return {
        "pool_size": POOL_SIZE,
        "draw_size": DRAW_SIZE,
        "base_stake": BASE_STAKE,
        "published_payout_ratio": PUBLISHED_PAYOUT_RATIO,
        "plays": plays,
    }


# ---------------------------------------------------------------------------

def _require_pick(pick: int) -> None:
    if pick not in OFFICIAL_PRIZES:
        raise ValueError(f"pick size must be one of {PLAY_SIZES}, got {pick}")


def _probit(p: float) -> float:
    """Inverse standard normal CDF (Acklam). Local to keep this module dependency-free."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be inside (0, 1)")
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = sqrt(-2 * log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = sqrt(-2 * log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


__all__ = [
    "BASE_STAKE",
    "DRAW_SIZE",
    "FLOATING_TIERS",
    "OFFICIAL_PRIZES",
    "PLAY_SIZES",
    "POOL_SIZE",
    "PUBLISHED_PAYOUT_RATIO",
    "PortfolioNull",
    "at_least_one_probability",
    "audit_payload",
    "break_even_odds",
    "break_even_per_number_probability",
    "draws_needed_for_shift",
    "expected_best_hits",
    "expected_hits",
    "hit_probabilities",
    "hits_variance",
    "minimum_detectable_shift",
    "portfolio_null",
    "prize_for_hits",
    "prize_table_without_floating",
    "return_to_player",
    "return_to_player_lower_bound",
    "tilted_hit_probabilities",
    "validate_prize_table",
]
