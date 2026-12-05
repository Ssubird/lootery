"""T6: the 2026 回归 effect, taken apart.

Numbers that came out LESS over the previous 365 draws came out MORE in 2026.  On fair draws a
year that extreme appears in about 0.5% of histories (t5).  This script asks what it looks
like and what it would be worth if it continued at the size seen in 2026.
"""
from __future__ import annotations

import sys
from math import comb

import numpy as np

import kfeat
import kfeat2

sys.stdout.reconfigure(encoding="utf-8")
D = kfeat2.load()
mat, periods = D["mat"], D["periods"]
T = len(mat)
cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])
L = 365
freq = np.full((T + 1, 80), np.nan)
freq[L:] = cs[L:] - cs[:-L]
noise = np.random.default_rng(0).random((T + 1, 80)) * 1e-6
rank = np.argsort(np.argsort(freq + noise, axis=1), axis=1)             # 0 = furthest behind
YEAR = {y: np.array([i for i in range(L, T) if periods[i][:4] == y]) for y in ("2022", "2023", "2024", "2025", "2026")}

print("1. hit rate by how far behind a number is over the previous 365 draws (fair = 0.250 everywhere)")
print(f"  {'year':>6}{'draws':>7}" + "".join(f"{lab:>11}" for lab in ("最落后1-8", "9-16", "17-32", "33-48", "49-64", "65-72", "最领先73-80")) + f"{'AUC z':>9}")
bins = ((0, 8), (8, 16), (16, 32), (32, 48), (48, 64), (64, 72), (72, 80))
for y, idx in YEAR.items():
    line = f"  {y:>6}{len(idx):>7}"
    for a, b in bins:
        sel = (rank[idx] >= a) & (rank[idx] < b)
        line += f"{mat[idx][sel].mean():>11.4f}"
    print(line + f"{kfeat2.auc_z(kfeat2.auc_per_draw(-freq, mat, idx))[1]:>+9.2f}")
se8 = np.sqrt(0.1875 / (8 * len(YEAR['2026'])))
print(f"  (2026 standard error of an 8-number bin: {se8:.4f}; of a 16-number bin: {se8 / np.sqrt(2):.4f})")

print("\n2. inside 2026, by quarter: hit rate of the 8 furthest behind / the 8 furthest ahead")
idx = YEAR["2026"]
for a in range(0, len(idx), 79):
    seg = idx[a:a + 79]
    if len(seg) < 40:
        continue
    lo = mat[seg][rank[seg] < 8].mean()
    hi = mat[seg][rank[seg] >= 72].mean()
    print(f"  {periods[seg[0]]}..{periods[seg[-1]]} ({len(seg)} draws): behind {lo:.4f}   ahead {hi:.4f}   (se {np.sqrt(0.1875 / (8 * len(seg))):.4f})")

print("\n3. other window lengths, 2026 only (AUC z of 'behind = better'; positive = 回归)")
for LL in (30, 60, 120, 240, 365, 500, 730, 1000):
    f = np.full((T + 1, 80), np.nan)
    f[LL:] = cs[LL:] - cs[:-LL]
    print(f"  L={LL:>4}: {kfeat2.auc_z(kfeat2.auc_per_draw(-f, mat, idx))[1]:+.2f}", end="")
print()

print("\n4. what the 2026 size would be worth if it simply continued (current prize table; NOT a forecast)")
order = np.argsort(freq[idx] + noise[idx], axis=1)
bar = {k: kfeat.breakeven_bar(k)[0] for k in (3, 4, 5)}
for k in (3, 4, 5):
    h = np.take_along_axis(mat[idx], order[:, :k], axis=1).sum(1)
    mu, sd = kfeat.null_stats(k)
    print(f"  选{k}: 2026 hits {h.mean():.3f} (fair {mu:.2f}, break-even {bar[k]:.3f}); realised return {kfeat.roi(k, h) + 1:.1%} of stake; "
          f"全中 {int((h == k).sum())} 次 (fair expectation {len(idx) * comb(20, k) / comb(80, k):.1f})")
print("  if the 2026 hit level were permanent (exact, Fisher non-central hypergeometric matched to the 2026 mean hits):")


def fisher_return(k: int, mean_hits: float, table: dict) -> float:
    def law(om):
        w = np.array([comb(k, h) * comb(80 - k, 20 - h) * om ** h for h in range(k + 1)], dtype=float)
        return w / w.sum()
    lo, hi = 0.2, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (law(mid) * np.arange(k + 1)).sum() < mean_hits else (lo, mid)
    return float(sum(law(lo)[h] * table.get(h, 0) for h in range(k + 1)) / 2)


for k, table, label in ((3, kfeat.PRIZE[3], ""), (4, kfeat.PRIZE[4], ""), (5, kfeat.PRIZE[5], ""), (5, {5: 1400, 4: 20, 3: 3}, " (派奖 +400)")):
    h = np.take_along_axis(mat[idx], order[:, :k], axis=1).sum(1).mean()
    print(f"    选{k}{label:<12} return per yuan {fisher_return(k, h, table):.1%}  (at the fair level {fisher_return(k, k / 4, table):.1%})")
