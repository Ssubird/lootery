"""M5: the mean-reversion model (长期回归) tested head-on.

The last two years of draws look slightly MORE even than chance (chi2 49.5 on 79 df).
If that were a real restoring force -- numbers that are behind get pulled back -- it would
be exactly the thing stage-fitting needs.  So: is it real, and what would it be worth?

1. How unusual is the evenness once you allow for having looked at many windows?
2. The restoring-force model itself:  P(n drawn at t) = 0.25 - kappa * (deficit of n over
   the last L draws) / L.   kappa is estimated on every era separately.
3. Playing it: buy the k numbers furthest behind over L draws, walk-forward.
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.stats import chi2

import kfeat

sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(20261124)
periods, dates, mat, pos, wd = kfeat.load()
T = len(mat)
cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])


def fair(t: int) -> np.ndarray:
    out = np.zeros((t, 80))
    np.put_along_axis(out, np.argsort(rng.random((t, 80)), axis=1)[:, :20], 1.0, axis=1)
    return out


def window_chi2(c: np.ndarray, L: int, stride: int = 10) -> np.ndarray:
    starts = np.arange(len(c) - 1 - L, -1, -stride)[::-1]
    cnt = c[starts + L] - c[starts]
    return ((cnt - L / 4) ** 2).sum(1) / (L * 0.1875) * 79 / 80, starts


print("=" * 104)
print("1. EVENNESS: chi2 of number counts inside a window (79 = fair; lower = more even than chance)")
print("=" * 104)
SIMS = 400
sim_cs = [np.vstack([np.zeros((1, 80)), np.cumsum(fair(T), 0)]) for _ in range(SIMS)]
print(f"  {'window L':>9}{'latest window':>15}{'lower-tail p':>14} | {'lowest of all windows':>22}{'where':>20}{'p allowing for the scan':>26}")
for L in (180, 365, 730, 1000):
    x, starts = window_chi2(cs, L)
    last = x[-1]
    i = int(np.argmin(x))
    null_min = np.array([window_chi2(c, L)[0].min() for c in sim_cs])
    print(f"  {L:>9}{last:>15.1f}{chi2.cdf(last, 79):>14.4f} | {x.min():>22.1f}{periods[starts[i]] + '..' + periods[starts[i] + L - 1]:>20}{(null_min <= x.min()).mean():>26.3f}")
null_any = np.array([min(window_chi2(c, L)[0].min() / 1.0 for L in (180, 365, 730, 1000)) for c in sim_cs])
obs_any = min(window_chi2(cs, L)[0].min() for L in (180, 365, 730, 1000))
print(f"  lowest chi2 over all four window lengths and all positions: {obs_any:.1f};  fair draws reach that or lower in {(null_any <= obs_any).mean():.1%} of simulated histories")

print()
print("=" * 104)
print("2. RESTORING FORCE: P(hit) = 0.25 - kappa * deficit/L   (kappa = 0 fair; kappa > 0 means laggards catch up)")
print("=" * 104)
ERAS = [("2021-2022", "2021001", "2022351"), ("2023-2024", "2023001", "2024352"), ("2025", "2025001", "2025351"), ("2026", "2026001", "2026999"), ("ALL", "2021001", "2026999")]
print(f"  {'L':>5} " + "".join(f"{name + ' kappa':>18}{'z':>7}" for name, _, _ in ERAS))
for L in (30, 100, 200, 365, 730):
    dev = np.full((T, 80), np.nan)
    dev[L:] = (cs[L:T] - cs[:T - L] - L / 4) / L          # share above/below 0.25 over the previous L draws
    line = f"  {L:>5} "
    for name, a, b in ERAS:
        sel = np.array([(a <= p <= b) for p in periods]) & ~np.isnan(dev[:, 0])
        if sel.sum() < 100:
            line += f"{'-':>18}{'':>7}"
            continue
        d, y = dev[sel], mat[sel] - 0.25
        slope = (d * y).sum() / (d * d).sum()
        # exact null by permuting which numbers are drawn within each draw
        null = []
        for _ in range(200):
            yp = np.take_along_axis(y, np.argsort(rng.random(y.shape), axis=1), axis=1)
            null.append((d * yp).sum() / (d * d).sum())
        line += f"{-slope:>18.4f}{-slope / np.std(null):>+7.2f}"
    print(line)
print("  (kappa = 1 would mean a number 10% behind over L draws is 10 points more likely next draw; break-even needs the")
print("   five chosen numbers at 0.284 instead of 0.25)")

print()
print("=" * 104)
print("3. PLAYING IT: each draw buy the k numbers furthest BEHIND over the last L draws (and, as a check, furthest AHEAD)")
print("=" * 104)
bar5 = kfeat.breakeven_bar(5)[0]
idx_all = np.arange(760, T)
print(f"  {'L':>5}{'side':>8}" + "".join(f"{name:>12}{'z':>6}" for name, _, _ in ERAS) + f"   (top-5 hits; fair 1.25, break-even {bar5:.3f})")
zs = []
for L in (30, 100, 200, 365, 730):
    cnt = np.zeros((T + 1, 80))
    cnt[L:] = cs[L:] - cs[:-L]
    for side, sign in (("behind", -1.0), ("ahead", 1.0)):
        line = f"  {L:>5}{side:>8}"
        for name, a, b in ERAS:
            idx = np.array([i for i in idx_all if a <= periods[i] <= b])
            if len(idx) < 100:
                line += f"{'-':>12}{'':>6}"
                continue
            h = kfeat.topk_hits(sign * cnt, mat, idx, 5)
            z = (h.mean() - 1.25) / (kfeat.null_stats(5)[1] / np.sqrt(len(idx)))
            zs.append(z)
            line += f"{h.mean():>12.4f}{z:>+6.2f}"
        print(line)
zs = np.array(zs)
print(f"  {len(zs)} cells: max z {zs.max():+.2f}, min z {zs.min():+.2f}, sd {zs.std():.2f}  (fair draws: sd ~1, extremes around +-2.5)")
