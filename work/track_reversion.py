"""Forward test of the one lead: "numbers furthest behind over 730 draws come back".

Registered 2026-11-24, before draw 2026314.  Nothing here may be changed after that.

Rule      each draw, the 5 numbers with the fewest appearances in the previous 730 draws
          (ties: longer current absence first, then the smaller number).  The 6th in the
          same order is listed for a 六码复式.
Question  fair draws (top-5 mean 1.25)  vs  the 2026 effect is real (mean 1.40)
Decision  sequential test, 5% false-keep, 80% power: add the score for each draw's hit
          count; DROP at <= -1.56, KEEP at >= +2.77.  If it is nothing, the expected time
          to DROP is about 120 draws.
Stake     none required.  If you buy anyway, use these numbers instead of others and do
          not raise the amount: on fair draws every number costs the same.

Refresh the data first (direct connection, the local proxy is rate-limited):
  curl.exe -sS -L --noproxy "*" -A "Mozilla/5.0" -e https://www.17500.cn/ -o D:\\lootery\\rawdata\\kl82_asc.txt https://data.17500.cn/kl82_asc.txt
"""
from __future__ import annotations

import math
import sys

import numpy as np

import kfeat

sys.stdout.reconfigure(encoding="utf-8")
START, WINDOW = "2026314", 730
SCORE = [-0.215, -0.053, 0.110, 0.273, 0.435, 0.598]     # log-likelihood ratio for 0..5 hits
KEEP, DROP = math.log(0.8 / 0.05), math.log(0.2 / 0.95)

periods, dates, mat, pos, wd = kfeat.load()
T = len(mat)
cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])


def picks(t: int, k: int = 6) -> list[int]:
    """Numbers to play for draw index t, using draws t-730..t-1 only."""
    count = cs[t] - cs[t - WINDOW]
    last = np.array([np.flatnonzero(mat[:t, n])[-1] if mat[:t, n].any() else -1 for n in range(80)])
    order = sorted(range(80), key=lambda n: (count[n], last[n], n))
    return [n + 1 for n in order[:k]]


total, state, rows = 0.0, "RUNNING", []
for t in range(T):
    if periods[t] < START or state != "RUNNING":
        continue
    p = picks(t)
    h = int(mat[t, np.array(p[:5]) - 1].sum())
    total += SCORE[h]
    rows.append((periods[t], p, h, total))
    state = "KEEP" if total >= KEEP else "DROP" if total <= DROP else "RUNNING"

print(f"forward test from {START}: {len(rows)} draws settled, score {total:+.2f}  (DROP <= {DROP:+.2f}, KEEP >= {KEEP:+.2f})  -> {state}")
if rows:
    hits = np.array([r[2] for r in rows])
    print(f"  top-5 hits so far: mean {hits.mean():.3f} (fair 1.25, break-even 1.42)")
    for per, p, h, c in rows[-10:]:
        print(f"    {per}: {' '.join(f'{v:02d}' for v in p[:5])} (+{p[5]:02d})  hits {h}  score {c:+.2f}")
nxt = picks(T)
count = cs[T] - cs[T - WINDOW]
print(f"next draw after {periods[-1]}: {' '.join(f'{v:02d}' for v in nxt[:5])}   sixth for a 复式: {nxt[5]:02d}")
print("  appearances in the last 730 draws (fair 182.5): " + "  ".join(f"{v:02d}:{int(count[v - 1])}" for v in nxt))
