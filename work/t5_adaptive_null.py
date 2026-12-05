"""T5: how often would the 2026 result of the stage-adaptive models appear on FAIR draws?

Real data: the per-draw online model scored AUC z +3.06 in 2026 and the 365-draw frequency
scored -3.19 (numbers behind over the last year came out more).  The same two statistics are
computed on simulated fair histories with the real calendar and 命盘 rows, both for the last
year only and for the best of the four walk-forward years (the honest comparison, since any
year could have been the one that stood out).
"""
from __future__ import annotations

import sys
import time

import numpy as np

import engine
import kfeat2

sys.stdout.reconfigure(encoding="utf-8")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
t0 = time.time()
D = kfeat2.load()
T = len(D["mat"])
periods = D["periods"]
YEARS = [np.array([i for i in range(engine.WF_START, T) if periods[i][:4] == y]) for y in ("2023", "2024", "2025", "2026")]


def stats(mat, pos):
    X, names, _, _ = kfeat2.build(D, mat=mat, pos=pos, external=False)
    online = engine.online_logit(X, mat, 0.02)
    f365 = X[:, :, names.index("freq365")].astype(float)
    zo = [kfeat2.auc_z(kfeat2.auc_per_draw(online, mat, y))[1] for y in YEARS]
    zf = [kfeat2.auc_z(kfeat2.auc_per_draw(f365, mat, y))[1] for y in YEARS]
    return zo, zf


zo, zf = stats(D["mat"], D["pos"])
print("real data, AUC z by year (2023, 2024, 2025, 2026):")
print("  online model (lr 0.02): " + "  ".join(f"{v:+.2f}" for v in zo))
print("  365-draw frequency    : " + "  ".join(f"{v:+.2f}" for v in zf))
sim = []
for i in range(N):
    sim.append(stats(*kfeat2.fair_draws(T, 5000 + i)))
    if (i + 1) % 50 == 0:
        print(f"  {i + 1}/{N} fair histories, {time.time() - t0:.0f}s", flush=True)
so, sf = np.array([s[0] for s in sim]), np.array([s[1] for s in sim])
print(f"\non {N} fair-draw histories:")
print(f"  online model, last year z >= {zo[3]:+.2f}: {(so[:, 3] >= zo[3]).mean():.1%}   |   best of the four years >= {zo[3]:+.2f}: {(so.max(1) >= zo[3]).mean():.1%}"
      f"   (fair: last-year z mean {so[:, 3].mean():+.2f}, sd {so[:, 3].std():.2f})")
print(f"  365-draw frequency, last year z <= {zf[3]:+.2f}: {(sf[:, 3] <= zf[3]).mean():.1%}   |   any year |z| >= {abs(zf[3]):.2f}: {(np.abs(sf).max(1) >= abs(zf[3])).mean():.1%}"
      f"   (fair: z mean {sf[:, 3].mean():+.2f}, sd {sf[:, 3].std():.2f})")
