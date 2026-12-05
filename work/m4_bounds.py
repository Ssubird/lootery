"""M4: model-first bounds -- how big COULD a pattern be, and how big MUST it be?

A. Static ball bias.  Upper bound (95%) on the spread of per-number probabilities that is
   still compatible with the draws, and what a player who KNEW the favoured numbers would get.
B. Hidden factors (two ball sets, machine states, regimes).  Eigenvalue test of the 80x80
   correlation matrix against simulated fair draws.
C. Stage patterns.  Assume exactly what stage-fitting needs: a set of numbers runs hot for
   L draws, then a new set.  Give the player the OPTIMAL rule for that world (it knows L,
   the stage boundaries and the structure).  Find how strong the pattern must be for that
   rule to reach break-even -- and what footprint a pattern of that strength leaves in the
   dispersion statistic.  Compare with the footprint actually present in the real draws.
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2

import kfeat

sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(20261124)
periods, dates, mat, pos, wd = kfeat.load()
T = len(mat)
BAR = {k: kfeat.breakeven_bar(k) for k in (3, 4, 5)}


def fair(t: int, r=rng) -> np.ndarray:
    out = np.zeros((t, 80))
    np.put_along_axis(out, np.argsort(r.random((t, 80)), axis=1)[:, :20], 1.0, axis=1)
    return out


# ------------------------------------------------------------------ A
print("=" * 108)
print("A. STATIC BALL BIAS: the most that could be hiding, and what it would be worth")
print("=" * 108)
order5 = np.sort(rng.standard_normal((20000, 80)), axis=1)[:, -5:].mean()
for label, m in (("all 2134 draws", mat), ("last 730 draws", mat[-730:]), ("last 365 draws", mat[-365:])):
    t = len(m)
    c = m.sum(0)
    x2 = ((c - t / 4) ** 2).sum() / (t * 0.1875) * 79 / 80
    lam = brentq(lambda v: ncx2.cdf(x2, 79, v) - 0.05, 1e-9, 2000) if chi2.cdf(x2, 79) > 0.05 else 0.0
    sum_d2 = lam * 0.1875 * (80 / 79) / t
    rms = np.sqrt(sum_d2 / 80)
    conc = np.sqrt(sum_d2 / (5 + 1 / 3))
    print(f"  {label:<15} chi2 {x2:6.1f} (p={1 - chi2.cdf(x2, 79):.2f})  95% bound on rms bias: +-{rms:.4f} ({rms / 0.25:.1%} relative)")
    print(f"      a player who KNEW the 5 best numbers (bias spread like a bell curve): rate {0.25 + order5 * rms:.4f}  -> top-5 hits {5 * (0.25 + order5 * rms):.3f}")
    print(f"      absolute worst case for the house (ALL hidden bias sits in just 5 numbers, and you know which): rate {0.25 + conc:.4f} -> top-5 hits {5 * (0.25 + conc):.3f}")
print(f"  break-even needs: 选5 rate {BAR[5][1]:.4f} (hits {BAR[5][0]:.3f})   选4 rate {BAR[4][1]:.4f}   选3 rate {BAR[3][1]:.4f}")

# ------------------------------------------------------------------ B
print()
print("=" * 108)
print("B. HIDDEN FACTORS (ball sets / machine states / regimes): top eigenvalues vs fair draws")
print("=" * 108)


def eig(m: np.ndarray, k: int = 3) -> np.ndarray:
    z = m - m.mean(0)
    return np.sort(np.linalg.eigvalsh(z.T @ z / len(m)))[::-1][:k]


for label, m in (("all draws", mat), ("last 600 draws", mat[-600:])):
    obs = eig(m)
    null = np.array([eig(fair(len(m))) for _ in range(300)])
    print(f"  {label:<15} top-3 eigenvalues {np.round(obs, 4)}   fair-draw mean {np.round(null.mean(0), 4)}  sd {np.round(null.std(0), 4)}"
          f"   p(larger) {[round(float((null[:, i] >= obs[i]).mean()), 2) for i in range(3)]}")
# what a two-ball-set world would look like
flag_at = np.quantile([eig(fair(T), 1)[0] for _ in range(200)], 0.95)
for delta in (0.02, 0.03, 0.05):
    hits = 0
    for _ in range(40):
        d = rng.choice([-delta, delta], 80)
        d -= d.mean()
        sets = rng.integers(0, 2, T)
        key = np.log(0.25 + np.where(sets[:, None] == 1, d, -d)) + rng.gumbel(size=(T, 80))
        m = np.zeros((T, 80))
        np.put_along_axis(m, np.argsort(-key, axis=1)[:, :20], 1.0, axis=1)
        hits += eig(m, 1)[0] > flag_at
    print(f"  if two ball sets differed by +-{delta:.2f} per number ({delta / 0.25:.0%}) and alternated at random: this test would flag it {hits / 40:.0%} of the time")

# ------------------------------------------------------------------ C
print()
print("=" * 108)
print("C. STAGE PATTERNS: how strong must a stage pattern be before the OPTIMAL stage-fitter breaks even?")
print("=" * 108)


def dispersion(m: np.ndarray, L: int) -> float:
    w = len(m) // L
    best = np.inf
    for off in (0, L // 2):                      # be generous to the pattern: take the weaker footprint
        seg = m[len(m) - w * L - off: len(m) - off] if off else m[len(m) - w * L:]
        if len(seg) < w * L:
            continue
        cnt = seg.reshape(w, L, 80).sum(1)
        best = min(best, float(((cnt - L / 4) ** 2).mean() / (L * 0.1875)))
    return best


def world(L: int, n_hot: int, odds: float, stages: int, seed: int):
    """Planted stage world + the optimal rule (most hits so far in the current stage)."""
    r = np.random.default_rng(seed)
    t = L * stages
    logw = np.zeros((t, 80))
    for s in range(stages):
        logw[s * L:(s + 1) * L, r.choice(80, n_hot, replace=False)] = np.log(odds)
    key = logw + r.gumbel(size=(t, 80))
    m = np.zeros((t, 80))
    np.put_along_axis(m, np.argsort(-key, axis=1)[:, :20], 1.0, axis=1)
    c = m.reshape(stages, L, 80).cumsum(1)
    before = np.concatenate([np.zeros((stages, 1, 80)), c[:, :-1]], axis=1).reshape(t, 80) + r.random((t, 80)) * 1e-6
    out = {}
    for k in (3, 5):
        top = np.argsort(-before, axis=1)[:, :k]
        out[k] = float(np.take_along_axis(m, top, axis=1).sum(1).mean())
    return out, float(m[logw > 0].mean()), m


obs_ratio, null_sd = {}, {}
for L in (15, 30, 60, 120, 240, 400):
    obs_ratio[L] = dispersion(mat, L)
    sims = np.array([dispersion(fair(T), L) for _ in range(200)])
    null_sd[L] = (float(sims.mean()), float(sims.std()))

print(f"  {'stage L':>8}{'hot nums':>9} | {'odds needed':>11}{'hot-number rate':>16}{'vs normal':>10} | {'footprint it leaves':>20}{'real draws':>11}{'fair mean':>10}{'sd':>7}{'gap':>9}")
for L in (15, 30, 60, 120, 240, 400):
    for n_hot in (5, 10, 20):
        stages = max(60, 24000 // L)

        def f(odds):
            return world(L, n_hot, odds, stages, 1000 + L + n_hot)[0][5] - BAR[5][0]
        if f(60.0) < 0:
            print(f"  {L:>8}{n_hot:>9} |   no strength of this pattern reaches break-even")
            continue
        odds = brentq(f, 1.0, 60.0, xtol=0.02)
        res, p_hot, m = world(L, n_hot, odds, stages, 1000 + L + n_hot)
        foot = dispersion(m[-T:] if len(m) >= T else m, L)
        mu, sd = null_sd[L]
        print(f"  {L:>8}{n_hot:>9} | {odds:>11.2f}{p_hot:>16.3f}{p_hot / 0.25 - 1:>+10.0%} | {foot:>20.3f}{obs_ratio[L]:>11.3f}{mu:>10.3f}{sd:>7.3f}{(foot - obs_ratio[L]) / sd:>8.0f}σ")

print()
print("  reading: 'footprint' is the dispersion ratio (1.00 = fair draws). A stage pattern strong enough for the")
print("  best possible stage-fitter to merely break even would push that ratio to the value shown; the real draws")
print("  sit at the fair value. 'gap' is how many standard deviations separate the two.")

# the planted example used in the model runs, for reference
m_syn, _, logw = kfeat.synthetic("stage", T)
res, p_hot, _ = world(30, 10, 1.33, 800, 5)
print(f"\n  reference: the pattern planted in the model check (10 numbers at {m_syn[logw > 0].mean():.3f} for 30 draws):")
print(f"    footprint {dispersion(m_syn, 30):.3f} (real {obs_ratio[30]:.3f}, fair {null_sd[30][0]:.3f} +- {null_sd[30][1]:.3f});"
      f"  optimal stage-fitter top-5 {res[5]:.3f}; oracle 1.53; break-even {BAR[5][0]:.3f}")
