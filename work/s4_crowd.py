"""S4: SSQ crowding under the 2026 rules -- re-validated out of sample, with number-level
and DYNAMIC (stage-dependent) features, plus what crowding now costs on tier 1.

Crowding of the winning red combination in a draw:
    crowd = N2 / (tickets * P(6 reds) * 15/16)            (1.0 = an average combination)
It is observable every draw, it is about people (not about the draw), so unlike number
prediction it is a learnable target.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from common import load_ssq

rows = [r for r in load_ssq() if r["sales"] > 0 and r["tiers"][1][0] > 0]
allrows = load_ssq()
RED_COMBOS = math.comb(33, 6)
idx_of = {r["period"]: i for i, r in enumerate(allrows)}
redmat = np.zeros((len(allrows), 33))
for i, r in enumerate(allrows):
    redmat[i, np.array(r["reds"]) - 1] = 1
cum = np.vstack([np.zeros((1, 33)), np.cumsum(redmat, 0)])
last = np.full((len(allrows) + 1, 33), -1.0)
for i in range(len(allrows)):
    last[i + 1] = np.where(redmat[i] > 0, i, last[i])


def crowd(r):
    return r["tiers"][1][0] / ((r["sales"] / 2) / RED_COMBOS * 15 / 16)


def static6(reds):
    v = sorted(reds)
    tails = [x % 10 for x in v]
    diffs = {abs(a - b) for i, a in enumerate(v) for b in v[i + 1:]}
    return [1.0 if v[-1] <= 31 else 0.0, (sum(v) - 102) / 21, sum(1 for a, b in zip(v, v[1:]) if b - a == 1),
            sum(1 for i in range(6) for j in range(i + 1, 6) if tails[i] == tails[j]), len(diffs) - 5, v[-1] - v[0]]


def pattern(reds):
    v = sorted(reds)
    tails = [x % 10 for x in v]
    diffs = {abs(a - b) for i, a in enumerate(v) for b in v[i + 1:]}
    return [sum(1 for a, b in zip(v, v[1:]) if b - a == 1), sum(1 for i in range(6) for j in range(i + 1, 6) if tails[i] == tails[j]),
            len(diffs) - 5, v[-1] - v[0], sum(1 for x in v if x % 2), 1.0 if v[-1] <= 31 else 0.0,
            max(b - a for a, b in zip(v, v[1:])), sum(1 for x in v if x <= 12)]


def dynamic(r):
    t = idx_of[r["period"]]
    v = np.array(r["reds"]) - 1
    gap = t - 1 - last[t, v]
    hot5 = (cum[t] - cum[max(0, t - 5)])[v]
    hot30 = (cum[t] - cum[max(0, t - 30)])[v]
    prev = redmat[t - 1, v].sum() if t > 0 else 0
    nb = 0.0
    if t > 0:
        p = redmat[t - 1]
        nb = sum(1 for x in v if (x > 0 and p[x - 1]) or (x < 32 and p[x + 1]))
    return [prev, hot5.sum(), hot30.sum(), gap.max(), gap.mean(), (gap >= 10).sum(), (gap >= 20).sum(), nb]


def onehot(reds):
    z = np.zeros(33)
    z[np.array(reds) - 1] = 1
    return list(z)


y = np.array([math.log(crowd(r)) for r in rows])
per = np.array([r["period"] for r in rows])
F = {
    "A static6 (repo model)": np.array([static6(r["reds"]) for r in rows]),
    "B number-level (33)": np.array([onehot(r["reds"]) for r in rows]),
    "C number + pattern": np.array([onehot(r["reds"]) + pattern(r["reds"]) for r in rows]),
    "D number + pattern + dynamic": np.array([onehot(r["reds"]) + pattern(r["reds"]) + dynamic(r) for r in rows]),
    "E dynamic only": np.array([dynamic(r) for r in rows]),
}
tr = (per >= "2014001") & (per <= "2024151")
te = per >= "2025001"
te25 = (per >= "2025001") & (per <= "2025151")
te26 = per >= "2026001"
print(f"train {tr.sum()} draws (2014-2024), test {te.sum()} draws (2025: {te25.sum()}, 2026: {te26.sum()})")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def fit(X, yv, lam):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (yv - yv.mean()))
    return mu, sd, w, yv.mean()


def predict(model, X):
    mu, sd, w, b = model
    return ((X - mu) / sd) @ w + b


print(f"\n  {'model':<32}{'lambda':>8}{'rho 2025':>10}{'rho 2026':>10}{'rho test':>10}{'R2 test':>9}  low-vs-high quintile payout ratio")
models = {}
tr_idx = np.flatnonzero(tr)
cut = int(len(tr_idx) * 0.8)
for name, X in F.items():
    best = None
    for lam in (1, 10, 30, 100, 300, 1000):
        m = fit(X[tr_idx[:cut]], y[tr_idx[:cut]], lam)
        s = spearman(predict(m, X[tr_idx[cut:]]), y[tr_idx[cut:]])
        if best is None or s > best[0]:
            best = (s, lam)
    m = fit(X[tr], y[tr], best[1])
    models[name] = m
    p = predict(m, X)
    r2 = 1 - ((y[te] - p[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
    q = np.quantile(p[te], [0.2, 0.8])
    lo, hi = y[te][p[te] <= q[0]], y[te][p[te] >= q[1]]
    print(f"  {name:<32}{best[1]:>8}{spearman(p[te25], y[te25]):>10.3f}{spearman(p[te26], y[te26]):>10.3f}{spearman(p[te], y[te]):>10.3f}{r2:>9.3f}"
          f"  {math.exp(np.median(hi) - np.median(lo)):.2f}x  (median crowd low {math.exp(np.median(lo)):.2f} / high {math.exp(np.median(hi)):.2f})")

# ---- which dynamic features carry it (standardised coefficients, model D)
mu, sd, w, b = models["D number + pattern + dynamic"]
names = [f"n{n:02d}" for n in range(1, 34)] + ["consec", "same_tail", "ac", "spread", "odd", "all<=31", "maxgap", "cnt<=12"] + \
        ["in_prev_draw", "hot5", "hot30", "omit_max", "omit_mean", "omit>=10", "omit>=20", "neighbor_prev"]
print("\n  dynamic + pattern coefficients (per +1 sd of the feature, effect on crowd):")
for nm, c in sorted(zip(names[33:], w[33:]), key=lambda z: -abs(z[1])):
    print(f"    {nm:<14} {math.exp(c) - 1:>+7.1%}")
num_w = w[:33] / sd[:33]
order = np.argsort(num_w)
print("\n  number popularity (effect on crowd of having the number in your six):")
print("    least popular: " + "  ".join(f"{i + 1:02d}({math.exp(num_w[i]) - 1:+.0%})" for i in order[:10]))
print("    most popular : " + "  ".join(f"{i + 1:02d}({math.exp(num_w[i]) - 1:+.0%})" for i in order[::-1][:10]))

# ---- direct, model-free look at the dynamic effect (2019-2026)
print("\n== model-free: crowd of the winning six vs how 'hot' they were (2019+), residual to model C ==")
resid = y - predict(models["C number + pattern"], F["C number + pattern"])
mod = per >= "2019001"
D = F["E dynamic only"]
for j, nm in ((0, "reds repeated from previous draw"), (1, "appearances in last 5 draws (sum over six)"), (5, "reds omitted >= 10 draws")):
    vals = D[mod, j]
    print(f"  {nm}")
    for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 9)) if j != 1 else ((0, 3), (4, 5), (6, 7), (8, 30)):
        sel = (vals >= lo) & (vals <= hi)
        if sel.sum() >= 15:
            print(f"     {lo}-{hi}: n={sel.sum():>4}  median crowd {math.exp(np.median(y[mod][sel])):.3f}   residual effect {math.exp(resid[mod][sel].mean()) - 1:+.1%}")

# ---- blue
print("\n== blue popularity: 16 * share, pooled N1/(N1+N2) by blue; train 2014-2024 vs test 2025-2026 ==")


def blue_pop(sel):
    out = {}
    for b in range(1, 17):
        g = [r for r, s in zip(rows, sel) if s and r["blue"] == b]
        n1 = sum(min(r["tiers"][0][0], 30) for r in g)
        n2 = sum(r["tiers"][1][0] for r in g)
        out[b] = 16 * n1 / (n1 + n2) if n2 else float("nan")
    return out


bt, bs = blue_pop(tr), blue_pop(te)
print("  blue : " + " ".join(f"{b:>5}" for b in range(1, 17)))
print("  train: " + " ".join(f"{bt[b]:>5.2f}" for b in range(1, 17)))
print("  test : " + " ".join(f"{bs[b]:>5.2f}" for b in range(1, 17)))
print(f"  train-test correlation {np.corrcoef([bt[b] for b in range(1, 17)], [bs[b] for b in range(1, 17)])[0, 1]:.2f};  "
      f"least popular (train): {sorted(bt, key=bt.get)[:4]}  most popular: {sorted(bt, key=bt.get)[-4:]}")

blast = {}
print("\n  blue dynamic: popularity vs draws since that blue last appeared (2019+)")
buckets = {}
for r in allrows:
    t = idx_of[r["period"]]
    if r["period"] >= "2019001" and r["sales"] > 0 and r["tiers"][1][0] > 0 and r["blue"] in blast:
        g = t - 1 - blast[r["blue"]]
        key = "0 (same as last draw)" if g == 0 else "1-5" if g <= 5 else "6-15" if g <= 15 else "16-30" if g <= 30 else "31+"
        rel = 16 * min(r["tiers"][0][0], 30) / (min(r["tiers"][0][0], 30) + r["tiers"][1][0]) / bt[r["blue"]]
        buckets.setdefault(key, []).append((min(r["tiers"][0][0], 30), r["tiers"][1][0], bt[r["blue"]]))
    blast[r["blue"]] = t
for key in ("0 (same as last draw)", "1-5", "6-15", "16-30", "31+"):
    g = buckets.get(key, [])
    if g:
        n1, n2 = sum(a for a, _, _ in g), sum(b for _, b, _ in g)
        base = np.mean([c for _, _, c in g])
        print(f"     omitted {key:<22} n={len(g):>4}  popularity {16 * n1 / (n1 + n2):.2f}  vs its long-run {base:.2f}  -> x{16 * n1 / (n1 + n2) / base:.2f}")

# ---- tier 1 under the 2026 rules: what co-winners cost
print("\n== tier 1 under the 2026 rules (period >= 2026014): prize vs number of winners ==")
new = [r for r in allrows if r["period"] >= "2026014" and r["tiers"][0][0] > 0]
n1 = np.array([r["tiers"][0][0] for r in new])
p1 = np.array([r["tiers"][0][1] for r in new])
print(f"  draws {len(new)};  winners per draw: median {np.median(n1):.0f}, mean {n1.mean():.1f}, max {n1.max():.0f};  draws with cap hit (N1*P1 >= 1亿): {(n1 * p1 >= 99.9e6).sum()}")
print(f"  mean prize per DRAW {p1.mean() / 1e6:.2f}M;  mean prize per WINNING TICKET {(n1 * p1).sum() / n1.sum() / 1e6:.2f}M")
for lo, hi in ((1, 3), (4, 6), (7, 10), (11, 16), (17, 99)):
    s = (n1 >= lo) & (n1 <= hi)
    if s.any():
        print(f"     winners {lo:>2}-{hi:<2}: draws {s.sum():>3} ({s.mean():.0%})  mean prize {p1[s].mean() / 1e6:>5.2f}M")
c2 = np.array([crowd(r) for r in new])
ok = np.isfinite(c2)
print(f"  rank corr(red crowd from tier 2, tier-1 winners) = {spearman(c2[ok], n1[ok]):.2f};  corr(red crowd, tier-1 prize) = {spearman(c2[ok], p1[ok]):.2f}")
for q0, q1, lab in ((0, 1 / 3, "least crowded third"), (1 / 3, 2 / 3, "middle third"), (2 / 3, 1, "most crowded third")):
    a, b2 = np.quantile(c2[ok], [q0, q1])
    s = ok & (c2 >= a) & (c2 <= b2)
    print(f"     {lab:<20} crowd {np.median(c2[s]):.2f}  tier-1 winners {n1[s].mean():>5.1f}  tier-1 prize {p1[s].mean() / 1e6:.2f}M  tier-2 prize {np.mean([r['tiers'][1][1] for r, f in zip(new, s) if f]) / 1e3:>4.0f}k")

# ---- the ticket to hold: least crowded region supported by the data
print("\n== candidate hold tickets: lowest predicted crowd inside the range actually observed in test draws ==")
m = models["C number + pattern"]
combos = np.array(list(combinations(range(1, 34), 6)), dtype=np.int16)
Xc = np.zeros((len(combos), 33 + 8))
Xc[np.arange(len(combos))[:, None], combos - 1] = 1
v = combos.astype(np.int32)
Xc[:, 33] = (np.diff(v, axis=1) == 1).sum(1)
tails = v % 10
Xc[:, 34] = sum((tails[:, i] == tails[:, j]) for i in range(6) for j in range(i + 1, 6))
tri = np.triu_indices(6, 1)
gaps = np.abs(v[:, :, None] - v[:, None, :])[:, tri[0], tri[1]]
gs = np.sort(gaps, axis=1)
Xc[:, 35] = 1 + (np.diff(gs, axis=1) > 0).sum(1) - 5
Xc[:, 36] = v[:, 5] - v[:, 0]
Xc[:, 37] = (v % 2).sum(1)
Xc[:, 38] = v[:, 5] <= 31
Xc[:, 39] = np.diff(v, axis=1).max(1)
Xc[:, 40] = (v <= 12).sum(1)
pc = predict(m, Xc)
ptest = predict(m, F["C number + pattern"])[te]
floor = np.quantile(ptest, 0.03)
print(f"  all {len(combos):,} combinations: predicted crowd p1 {math.exp(np.quantile(pc, .01)):.2f} / median {math.exp(np.median(pc)):.2f} / p99 {math.exp(np.quantile(pc, .99)):.2f}")
print(f"  support floor (3rd percentile of predictions on real test draws): crowd {math.exp(floor):.2f}")
cand = np.flatnonzero((pc >= floor) & (pc <= np.quantile(ptest, 0.08)))
rng = np.random.default_rng(20261123)
rng.shuffle(cand)
picked = []
for i in cand:
    s = set(combos[i].tolist())
    if all(len(s & set(combos[j].tolist())) <= 2 for j in picked):
        picked.append(i)
    if len(picked) == 5:
        break
blues = sorted(bt, key=bt.get)[:5]
for i, bl in zip(picked, blues):
    print(f"     {' '.join(f'{x:02d}' for x in combos[i])} + {bl:02d}   predicted red crowd {math.exp(pc[i]):.2f}x, blue {bt[bl]:.2f}x")
print("  (illustrative draws from a region of ~%d combinations; any ticket from that region is equivalent)" % len(cand))
np.save(r"D:\lootery\work\ssq_crowd_pred.npy", pc.astype(np.float32))
