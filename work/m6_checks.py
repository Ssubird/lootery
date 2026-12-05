"""M6: final checks behind the write-up.

1. Are the positive-ROI cells anything but a 选五中五 landing by luck?
2. Spread of z-scores in the sealed test across all base models.
3. The one lead (2026: numbers furthest behind over 730 draws came back): year by year,
   in money, and how a pre-registered sequential test would have judged it each year.
4. SSQ crowding: does a boosted model beat the ridge model out of sample?
"""
from __future__ import annotations

import math
import sys
from math import comb

import lightgbm as lgb
import numpy as np

import kfeat
import ssqcrowd as sc

sys.stdout.reconfigure(encoding="utf-8")
periods, dates, mat, pos, wd = kfeat.load()
T = len(mat)
H0 = periods.index(kfeat.HOLDOUT_FIRST_PERIOD)
P = {}
for f in ("preds_m1.npz", "preds_m2.npz"):
    z = np.load(rf"D:\lootery\work\{f}")
    for n in z["names"]:
        P[str(n)] = z[str(n)]
dev, test = np.arange(kfeat.WF_START, H0), np.arange(H0, T)

print("=" * 100)
print("1. 选五中五 counts (each one is worth 1000 yuan and decides the ROI column)")
print("=" * 100)
for label, idx in (("development", dev), ("sealed test", test)):
    n5 = {n: int((kfeat.topk_hits(P[n], mat, idx, 5) == 5).sum()) for n in P}
    exp = len(idx) * comb(20, 5) / comb(80, 5)
    print(f"  {label:<12} draws {len(idx):>4}: 中5 per model {list(n5.values())}  total {sum(n5.values())}  (fair expectation {exp:.2f} per model, {exp * len(P):.1f} in total)")

print()
print("=" * 100)
print("2. sealed-test z-scores of the 14 base models x top-3/4/5/10/20")
print("=" * 100)
zs = np.array([kfeat.summarize(n, P[n], mat, test)[f"z{k}"] for n in P for k in (3, 4, 5, 10, 20)])
print(f"  {len(zs)} cells: mean {zs.mean():+.2f}, sd {zs.std():.2f}, max {zs.max():+.2f}, min {zs.min():+.2f}   (fair draws: mean 0, sd 1, extremes about +-2.5)")

print()
print("=" * 100)
print("3. THE ONE LEAD: buy the 5 numbers furthest behind over the last 730 draws")
print("=" * 100)
cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])
L = 730
score = np.full((T + 1, 80), np.nan)
score[L:] = -(cs[L:] - cs[:-L])
bar = {k: kfeat.breakeven_bar(k)[0] for k in (3, 4, 5)}
print(f"  {'year':>6}{'draws':>7}" + "".join(f"{'top' + str(k):>9}{'z':>7}{'ROI':>8}" for k in (3, 4, 5)) + f"{'中5':>5}")
for y in ("2023", "2024", "2025", "2026"):
    idx = np.array([i for i in range(L, T) if periods[i][:4] == y])
    line = f"  {y:>6}{len(idx):>7}"
    for k in (3, 4, 5):
        h = kfeat.topk_hits(score, mat, idx, k)
        mu, sd = kfeat.null_stats(k)
        line += f"{h.mean():>9.4f}{(h.mean() - mu) / (sd / math.sqrt(len(idx))):>+7.2f}{kfeat.roi(k, h):>+8.1%}"
    print(line + f"{int((kfeat.topk_hits(score, mat, idx, 5) == 5).sum()):>5}")
print(f"  {'fair':>6}{'':>7}{0.75:>9.4f}{'':>15}{1.0:>9.4f}{'':>15}{1.25:>9.4f}")
print(f"  {'needs':>6}{'':>7}{bar[3]:>9.4f}{'':>15}{bar[4]:>9.4f}{'':>15}{bar[5]:>9.4f}   <- break-even")
idx26 = np.array([i for i in range(L, T) if periods[i][:4] == "2026"])
h26 = kfeat.topk_hits(score, mat, idx26, 5)
print("  2026 by 30-draw stage (top-5 hits): " + " ".join(f"{h26[a:a + 30].mean():.2f}" for a in range(0, len(h26) - 19, 30)))

# pre-registered sequential test: fair (mean 1.25) vs 'the 2026 effect is real' (mean 1.40)
def fisher(om):
    w = np.array([comb(5, h) * comb(75, 20 - h) * om ** h for h in range(6)], dtype=float)
    return w / w.sum()
lo, hi = 1.0, 3.0
for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if (fisher(mid) * np.arange(6)).sum() < 1.40 else (lo, mid)
LLR = np.log(fisher(lo) / fisher(1.0))
A, B = math.log(0.8 / 0.05), math.log(0.2 / 0.95)
print(f"\n  sequential test (alpha 5%, power 80%): add {np.round(LLR, 3)} for 0..5 hits; stop at >= {A:+.2f} (keep) or <= {B:+.2f} (drop)")
for y in ("2023", "2024", "2025", "2026"):
    idx = np.array([i for i in range(L, T) if periods[i][:4] >= y])
    h = kfeat.topk_hits(score, mat, idx, 5).astype(int)
    c = np.cumsum(LLR[h])
    stop = next((j for j, v in enumerate(c) if v >= A or v <= B), None)
    if stop is None:
        print(f"    started {y}001: still undecided after {len(c)} draws (sum {c[-1]:+.2f})")
    else:
        print(f"    started {y}001: {'KEEP' if c[stop] >= A else 'DROP'} after {stop + 1} draws")
# how often does the rule 'look this good in some year' when draws are fair?
rng = np.random.default_rng(3)
best = []
for _ in range(300):
    m = np.zeros((T, 80))
    np.put_along_axis(m, np.argsort(rng.random((T, 80)), axis=1)[:, :20], 1.0, axis=1)
    c2 = np.vstack([np.zeros((1, 80)), np.cumsum(m, 0)])
    zmax = -9
    for LL in (30, 100, 200, 365, 730):
        s2 = np.full((T + 1, 80), np.nan)
        s2[LL:] = c2[LL:] - c2[:-LL]
        for sign in (1.0, -1.0):
            for y in ("2023", "2024", "2025", "2026"):
                idx = np.array([i for i in range(760, T) if periods[i][:4] == y])
                hh = kfeat.topk_hits(sign * s2, m, idx, 5)
                zmax = max(zmax, (hh.mean() - 1.25) / (0.9434 / math.sqrt(len(idx))))
    best.append(zmax)
print(f"\n  on FAIR simulated draws, the best of the same 40 (window x side x year) cells reaches z >= +2.86 in {(np.array(best) >= 2.86).mean():.0%} of histories (median best {np.median(best):+.2f})")

print()
print("=" * 100)
print("4. SSQ crowding (a target that IS learnable): ridge vs boosted trees, out of sample 2025-2026")
print("=" * 100)
hist = sc.History()
X, y, per, idx = sc.dataset(hist)
tr, te = (per >= "2014001") & (per <= "2024151"), per >= "2025001"
ridge, lam = sc.fit_cv(X[tr], y[tr])
pr = sc.predict(ridge, X[te])
gb = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.02, num_leaves=7, min_child_samples=30, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.6, reg_lambda=5.0, verbose=-1, random_state=1).fit(X[tr], y[tr])
pg = gb.predict(X[te])
for name, p in (("ridge (49 features)", pr), ("LightGBM", pg), ("average of both", (pr + pg) / 2)):
    q = np.quantile(p, [0.2, 0.8])
    lo_, hi_ = y[te][p <= q[0]], y[te][p >= q[1]]
    print(f"  {name:<20} rank corr {sc.spearman(p, y[te]):.3f}   R2 {1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum():.3f}"
          f"   crowd in lowest fifth {math.exp(np.median(lo_)):.2f} vs highest fifth {math.exp(np.median(hi_)):.2f}")
