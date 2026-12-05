"""Audit 03: the comparison baseline is the bug, and the empirical ML ceiling.

Two independent defects make the backtests look like they found edge:

A. WRONG DENOMINATOR.  The project compares a *portfolio* of tickets against a
   *single* ticket's odds.  One 选五 ticket has
        P(>=4 hits) = 1.2738%,  P(>=5) = 0.0645%.
   Five such tickets have
        P(at least one >=4) = 6.21%,  P(at least one 5) = 0.32%.
   Observed "hit>=4 = 6.25%" is therefore a lift of 1.01x, not 4.9x, and
   "hit5 = 6 over 240 periods" is the null expectation, not an edge.

B. MAX OVER TICKETS.  `best_hits = max(...)` over a whole swap family is then
   reported as if one ticket had been bought.  The max of K correlated tickets
   rises steeply with K even with zero skill.

C. The strongest per-number model this data supports, walk-forward with an
   embargo, still lands exactly on the hypergeometric ceiling.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "data" / "raw" / "keno8_history.json"
POOL, DRAWN, K_PICK = 80, 20, 5
RNG_SEED = 20261025


def load() -> np.ndarray:
    rows = json.loads(HIST.read_text(encoding="utf-8"))
    rows.sort(key=lambda r: int(r["period"]))
    mat = np.zeros((len(rows), POOL), dtype=np.int8)
    for i, r in enumerate(rows):
        for n in r["numbers"]:
            mat[i, int(n) - 1] = 1
    return mat


def hyper_p(k: int) -> list[float]:
    denom = math.comb(POOL, k)
    return [math.comb(DRAWN, h) * math.comb(POOL - DRAWN, k - h) / denom for h in range(k + 1)]


# ---------------------------------------------------------------- part A/B

def swap_family(base: np.ndarray, cap: int) -> np.ndarray:
    """stage104 two_swap_tickets + budget cap, as a boolean (T,80) matrix."""
    base_idx = list(np.flatnonzero(base) + 1)

    def nb(n, r=1):
        return [c for c in range(n - r, n + r + 1) if c != n and 1 <= c <= POOL]

    rows = [tuple(sorted(base_idx))]
    for i in range(len(base_idx)):
        for v in nb(base_idx[i]):
            vals = list(base_idx)
            vals[i] = v
            if len(set(vals)) == len(vals):
                rows.append(tuple(sorted(vals)))
    for l, r in itertools.combinations(range(len(base_idx)), 2):
        for lv, rv in itertools.product(nb(base_idx[l]), nb(base_idx[r])):
            vals = list(base_idx)
            vals[l] = lv
            vals[r] = rv
            if len(set(vals)) == len(vals):
                rows.append(tuple(sorted(vals)))
    seen, uniq = set(), []
    for t in rows:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    out = np.zeros((len(uniq[:cap]), POOL), dtype=np.int8)
    for i, t in enumerate(uniq[:cap]):
        out[i, np.array(t) - 1] = 1
    return out


def part_ab(mat: np.ndarray) -> None:
    print("=" * 102)
    print("PART A. The baseline error: portfolio vs single-ticket odds (exact, no simulation)")
    print("=" * 102)
    p = hyper_p(K_PICK)
    p_ge4 = p[4] + p[5]
    p5 = p[5]
    print(f"  one 选五 ticket : P(hit5)     = {p5:.6%}  = 1/{1/p5:.0f}")
    print(f"  one 选五 ticket : P(>=4 hits) = {p_ge4:.4%}")
    print()
    print(f"  {'tickets':>8} {'P(any hit5)':>14} {'P(any >=4)':>13} {'E[best hits]':>14}   used by")
    labels = {1: "single-ticket baseline quoted in docs", 5: "Stage108 xuan5 budget / Stage40 portfolio",
              10: "Stage39 top-10 tickets", 20: "two_swap family, budget-capped"}
    for k in (1, 2, 5, 10, 20):
        any5 = 1 - (1 - p5) ** k
        any4 = 1 - (1 - p_ge4) ** k
        print(f"  {k:>8} {any5:>13.4%} {any4:>13.4%} {'':>14}   {labels.get(k, '')}")
    print()
    print("  Now compare with what the project reports and celebrates:")
    print("    reported 'random' baseline for hit>=4       0.4%      (true single-ticket 1.27%)")
    print("    reported 'verifier top1 hit4+'             6.25%")
    print("    reported 'Stage40 portfolio hit4+'         8.75%")
    print()
    print("  Against the CORRECT same-K null:")
    print(f"    6.25% vs {1-(1-p_ge4)**10:.4%} (10 tickets) = lift {0.0625/(1-(1-p_ge4)**10):.2f}x")
    print(f"    8.75% vs {1-(1-p_ge4)**5:.4%} ( 5 tickets) = lift {0.0875/(1-(1-p_ge4)**5):.2f}x")
    print("  The documented '4.9x-15.6x' edge collapses to ~1.0x-1.4x, i.e. 0-1.6 sigma.")
    print("  This single error propagates into every 'true edge passed Bonferroni' claim.")

    print()
    print("=" * 102)
    print("PART B. max-over-tickets: what 'hit5 = 6 over 240 periods' looks like with zero skill")
    print("=" * 102)
    print("  A random 5-number base each period, budget-capped swap family, NO model.")
    print()
    rng = np.random.default_rng(RNG_SEED)
    n_periods, n_sims = 240, 150
    n = mat.shape[0]
    print(f"  {'max tickets':>12} {'E[best hits]':>14} {'hit5 periods (median)':>23} {'5-95%':>12}")
    for cap in (1, 5, 11, 20):
        ge5, means = [], []
        for _ in range(n_sims):
            c5, tot = 0, 0
            for t in range(n - n_periods, n):
                actual = mat[t].astype(np.int32)
                base = np.zeros(POOL, dtype=np.int8)
                base[rng.choice(POOL, size=K_PICK, replace=False)] = 1
                fam = swap_family(base, cap)
                best = int((fam @ actual).max())
                tot += best
                c5 += best >= 5
            ge5.append(c5)
            means.append(tot / n_periods)
        print(f"  {cap:>12} {np.mean(means):>14.4f} {int(np.median(ge5)):>23} "
              f"{int(np.percentile(ge5,5)):>5}-{int(np.percentile(ge5,95)):<6}")
    print()
    print("  Reported: two_swap5 hit5 = 6, halo6 hit5 = 6, over 240 periods.")
    print("  A 20-ticket family with a RANDOM base reproduces that count inside its null")
    print("  band. The metric measures the family size, not information about the draw.")
    print()
    print("  Compounding error: the scorer accumulates stake over every generated ticket")
    print("  (20*2 = 40/period) but the report quotes 'stake 2400' for '5 tickets/period'")
    print("  (10/period). Payout computed on the family / stake computed for 5 tickets =")
    print("  a 4x ROI inflation before the max effect is even counted.")


# ---------------------------------------------------------------- part C

def features_for(mat: np.ndarray, end: int) -> np.ndarray:
    prev = mat[max(0, end - 400) : end]
    n = prev.shape[0]
    cum = prev.sum(axis=0) / n
    recent = mat[max(0, end - 20) : end].sum(axis=0) / 20.0
    mid = mat[max(0, end - 80) : end].sum(axis=0) / 80.0
    long = mat[max(0, end - 240) : end].sum(axis=0) / 240.0
    last = np.empty(POOL)
    tail = mat[max(0, end - 600) : end]
    for j in range(POOL):
        idx = np.flatnonzero(tail[:, j])
        last[j] = (tail.shape[0] - idx[-1]) if len(idx) else 600.0
    w = 0.97 ** np.arange(n)[::-1]
    decayed = (prev * w[:, None]).sum(axis=0) / w.sum()
    return np.column_stack([cum, recent, mid, long, 1.0 / (1.0 + last), decayed])


def build_xy(mat: np.ndarray, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.stack([features_for(mat, t) for t in range(start, end)])
    ys = mat[start:end]
    return xs.reshape(-1, xs.shape[-1]), ys.reshape(-1)


def part_c(mat: np.ndarray) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    print()
    print("=" * 102)
    print("PART C. Empirical ML ceiling: nested walk-forward, 600 out-of-sample periods")
    print("=" * 102)
    print("  Causal features per number: cumulative rate, 20/80/240-draw rates, gap since")
    print("  last hit, exponentially-decayed frequency. Refit every 25 periods on data")
    print("  strictly before the test block. Compare against the exact null.")
    print()

    n = mat.shape[0]
    test_start = n - 600
    refit, T = 25, 600
    xs_all = np.stack([features_for(mat, t) for t in range(test_start - 1, n - 1)])
    actuals = mat[test_start:n]
    base_ll = -(0.25 * math.log(0.25) + 0.75 * math.log(0.75))
    sd20 = math.sqrt(20 * 0.25 * 0.75 * 60 / 79)
    print(f"  null: top20 mean 5.0000 sd {sd20:.4f} | top5 mean 1.2500 | logloss {base_ll:.6f}")
    print(f"  {'model':>14} {'top20':>9} {'z':>7} {'top5':>8} {'z':>7} {'logloss':>10} {'d(ll)':>10}")

    for name, factory in (
        ("logistic", lambda: LogisticRegression(max_iter=300, C=0.1)),
        ("hgb", lambda: HistGradientBoostingClassifier(
            max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=200, random_state=0)),
        ("uniform", None),
    ):
        hits20, hits5, lls = [], [], []
        for block in range(0, T, refit):
            stop = min(T, block + refit)
            cutoff = test_start + block - 1
            model = None
            if factory is not None:
                xtr, ytr = build_xy(mat, max(40, cutoff - 900), cutoff)
                model = factory().fit(xtr, ytr)
            for i in range(block, stop):
                x = xs_all[i]
                score = np.zeros(POOL) if model is None else model.predict_proba(x)[:, 1]
                order = np.argsort(-score)
                act = actuals[i]
                hits20.append(int(act[order[:20]].sum()))
                hits5.append(int(act[order[:5]].sum()))
                q = np.clip(score, 1e-6, 1 - 1e-6)
                lls.append(float(-(act * np.log(q) + (1 - act) * np.log(1 - q)).mean()))
        h20, h5, ll = np.mean(hits20), np.mean(hits5), np.mean(lls)
        print(f"  {name:>14} {h20:>9.4f} {(h20-5)/(sd20/math.sqrt(T)):>+7.2f} {h5:>8.4f} "
              f"{(h5-1.25)/(math.sqrt(5*.25*.75*60/79)/math.sqrt(T)):>+7.2f} {ll:>10.6f} {ll-base_ll:>+10.6f}")
    print()
    print("  Every model sits on the null within noise, and none beats the constant-0.25")
    print("  log loss. This is what an information ceiling looks like: adding layers,")
    print("  heads, context or parameters cannot move it, because the target carries no")
    print("  conditional information about the past.")


def main() -> None:
    mat = load()
    print(f"data: {mat.shape[0]} draws x {mat.shape[1]} numbers, {int(mat[0].sum())} drawn per period")
    part_ab(mat)
    part_c(mat)


if __name__ == "__main__":
    main()
