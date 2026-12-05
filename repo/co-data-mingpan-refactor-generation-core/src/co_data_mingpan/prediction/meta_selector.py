"""Integrated number selection with evidence-gated source switching.

The design problem
------------------
There are several ranking sources (mingpan / data / fusion / residual) and each is
individually indistinguishable from a random 20-of-80 draw over 1 800+ periods. A
router that "switches to whichever source has been hot lately" is therefore
guaranteed to chase noise: audit 05 measured exactly that failure mode, where a
trailing-performance gate looked like +2.9 sigma until its leakage was removed and
then sat at -1.1 sigma.

So the switch is ordered by *increasing* amount of evidence required:

1. ``aggregate`` (default) -- reciprocal-rank fusion of every source. When sources
   are equally uninformative, combining them is the statistically correct move: it
   cancels each source's idiosyncratic noise instead of betting on one. This is
   what "整合" should mean.
2. ``single`` -- use one source alone, and only when that source's own out-of-sample
   hit advantage survives a Bonferroni correction across all sources. With four
   sources and 1 800 periods, that is a demanding bar.
3. ``abstain`` -- when even aggregation cannot be shown to beat the null and the
   caller asked for honesty about that.

The module never invents an edge: on this data it resolves to ``aggregate`` every
period, which is the correct behaviour, and the reason string says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

POOL_SIZE = 80
DRAW_SIZE = 20
RRF_K = 60.0
# z a single source must clear, after dividing alpha by the number of sources.
DEFAULT_ALPHA = 0.05
MODES = ("aggregate", "single", "abstain")


@dataclass(frozen=True)
class SelectionDecision:
    """What to output for this period, and the evidence behind it."""

    mode: str
    numbers: tuple[int, ...]
    sources: tuple[str, ...]
    reason: str
    evidence: Mapping[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "numbers": list(self.numbers),
            "sources": list(self.sources),
            "reason": self.reason,
            "evidence": {k: round(v, 4) for k, v in self.evidence.items()},
        }


def null_mean_per_pick(pick: int) -> float:
    return pick * DRAW_SIZE / POOL_SIZE


def null_sd_per_period(pick: int) -> float:
    """Hypergeometric sd of the hit count for a ``pick``-number ticket."""
    p = DRAW_SIZE / POOL_SIZE
    return math.sqrt(pick * p * (1 - p) * (POOL_SIZE - pick) / (POOL_SIZE - 1))


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[int]],
    *,
    weights: Mapping[str, float] | None = None,
    k: float = RRF_K,
) -> tuple[int, ...]:
    """RRF over per-source rankings; deterministic tie-break on the number itself.

    Each source contributes ``w / (k + rank)`` to every number it ranks. Because
    rank position is the only information any source carries, RRF is the natural
    way to combine them without pretending a score is a probability.
    """
    if not rankings:
        raise ValueError("at least one ranking is required")
    if k <= 0:
        raise ValueError("k must be positive")
    weights = weights or {}
    scores: dict[int, float] = {}
    for name, ranking in rankings.items():
        weight = float(weights.get(name, 1.0))
        if weight < 0:
            raise ValueError(f"weight for {name!r} must be non-negative")
        seen: set[int] = set()
        for rank, number in enumerate(ranking, start=1):
            value = int(number)
            if not 1 <= value <= POOL_SIZE:
                raise ValueError(f"{name}: number out of range: {number}")
            if value in seen:
                continue
            seen.add(value)
            scores[value] = scores.get(value, 0.0) + weight / (k + rank)
    if not scores:
        raise ValueError("all rankings were empty")
    return tuple(sorted(scores, key=lambda number: (-scores[number], number)))


def source_z_scores(
    hits_by_source: Mapping[str, Sequence[int]],
    *,
    pick: int,
    window: int | None = None,
) -> dict[str, float]:
    """Per-source z of the mean hit count against the exact hypergeometric null."""
    mean_null = null_mean_per_pick(pick)
    sd = null_sd_per_period(pick)
    out: dict[str, float] = {}
    for name, values in hits_by_source.items():
        series = list(values) if window is None else list(values)[-window:]
        n = len(series)
        if n == 0:
            out[name] = 0.0
            continue
        mean = sum(series) / n
        out[name] = (mean - mean_null) / (sd / math.sqrt(n))
    return out


def z_threshold(n_sources: int, *, alpha: float = DEFAULT_ALPHA) -> float:
    """One-sided z needed to survive a Bonferroni correction across sources."""
    if n_sources < 1:
        raise ValueError("n_sources must be >= 1")
    p = alpha / n_sources
    return _probit(1.0 - p)


def select(
    rankings: Mapping[str, Sequence[int]],
    *,
    pick: int = 5,
    history: Mapping[str, Sequence[int]] | None = None,
    weights: Mapping[str, float] | None = None,
    alpha: float = DEFAULT_ALPHA,
    allow_abstain: bool = False,
) -> SelectionDecision:
    """Choose ``pick`` numbers, switching source only on corrected evidence.

    ``history`` maps source name -> realised hit counts for *already settled*
    periods of that source's ``pick``-number picks. It must be strictly prior to the
    period being predicted; passing the current period is the leakage that made the
    earlier gating experiment look significant.
    """
    if pick < 1:
        raise ValueError("pick must be >= 1")
    history = history or {}
    names = tuple(rankings)
    z = source_z_scores({name: history.get(name, ()) for name in names}, pick=pick)
    threshold = z_threshold(len(names), alpha=alpha)
    best = max(z, key=lambda name: z[name]) if z else None

    if best is not None and z[best] >= threshold:
        return SelectionDecision(
            mode="single",
            numbers=tuple(list(rankings[best])[:pick]),
            sources=(best,),
            reason=(
                f"{best} cleared the Bonferroni bar: z={z[best]:+.2f} >= {threshold:.2f} "
                f"over {len(names)} sources"
            ),
            evidence=z,
        )

    aggregated = reciprocal_rank_fusion(rankings, weights=weights)
    evidence = {**z, "threshold": threshold}
    if allow_abstain and all(abs(value) < 1.0 for value in z.values()):
        return SelectionDecision(
            mode="abstain",
            numbers=tuple(),
            sources=names,
            reason=(
                "no source is distinguishable from the null and abstain was requested; "
                "an empty selection is the honest output, not a worse one"
            ),
            evidence=evidence,
        )
    return SelectionDecision(
        mode="aggregate",
        numbers=tuple(aggregated[:pick]),
        sources=names,
        reason=(
            f"aggregated {len(names)} sources via reciprocal-rank fusion; no source cleared "
            f"the Bonferroni bar (best {best}={z.get(best, 0.0):+.2f} < {threshold:.2f})"
        ),
        evidence=evidence,
    )


def _probit(p: float) -> float:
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
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


__all__ = [
    "DEFAULT_ALPHA",
    "MODES",
    "RRF_K",
    "SelectionDecision",
    "null_mean_per_pick",
    "null_sd_per_period",
    "reciprocal_rank_fusion",
    "select",
    "source_z_scores",
    "z_threshold",
]
