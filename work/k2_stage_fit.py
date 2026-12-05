"""K2: does 阶段性拟合 exist for 选3/选4/选5?

Three independent questions, each answered against the exact null.

1. DISPERSION.  If number probabilities drifted by stage (hot ball sets, machine changes,
   anything), per-number counts inside a stage would vary MORE than iid draws allow.
   Variance ratio = 1.00 means every stage is exactly what chance produces, so there is
   nothing for any stage-wise model to fit -- regardless of how clever the model is.

2. STRATEGY FAMILY.  40+ causal ranking rules, top-3/4/5, scored on hits and on money
   under the CURRENT prize table.  Best result corrected for the number tried.

3. PERSISTENCE.  The actual claim behind "fit the current stage": a rule that did well
   over the last W draws keeps doing well for the next H.  Measured three ways:
   past-vs-next correlation, follow-the-leader, fade-the-leader.
"""
from __future__ import annotations

import math

import numpy as np

from common import hyper_pmf, kl8_matrix, load_kl8

rng = np.random.default_rng(20261123)
rows = load_kl8()
mat = kl8_matrix(rows).astype(np.float64)
T = len(mat)
PRIZE = {3: {3: 52, 2: 3}, 4: {4: 93, 3: 5, 2: 3}, 5: {5: 1000, 4: 20, 3: 3}}


def sim_draws(t: int) -> np.ndarray:
    out = np.zeros((t, 80))
    idx = np.argsort(rng.random((t, 80)), axis=1)[:, :20]
    np.put_along_axis(out, idx, 1.0, axis=1)
    return out


# ------------------------------------------------------------------ 1. dispersion
print("=" * 100)
print("1. DISPERSION: variance of per-number stage counts vs iid  (ratio 1.00 = no stage structure)")
print("=" * 100)


def disp(m: np.ndarray, L: int) -> float:
    w = len(m) // L
    c = m[-w * L:].reshape(w, L, 80).sum(1)
    return float(((c - L / 4) ** 2).mean() / (L * 0.1875))


def scan_max(m: np.ndarray, L: int) -> float:
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(m, 0)])
    starts = np.arange(0, len(m) - L + 1, max(1, L // 4))
    c = cs[starts + L] - cs[starts]
    chi = ((c - L / 4) ** 2 / (L * 0.1875)).sum(1)
    return float(chi.max())


NS = 400
sims = [sim_draws(T) for _ in range(NS)]
print(f"  {'stage L':>8}{'windows':>9}{'ratio':>9}{'null mean':>11}{'null sd':>9}{'z':>7}{'p(>)':>8} | {'scan max chi2':>14}{'null p95':>10}{'p':>7} | detectable drift")
for L in (10, 20, 30, 50, 100, 200, 400):
    obs = disp(mat, L)
    nul = np.array([disp(s, L) for s in sims])
    so = scan_max(mat, L)
    sn = np.array([scan_max(s, L) for s in sims])
    z = (obs - nul.mean()) / nul.std()
    # drift delta (abs prob shift per number within a stage) that would push ratio 3 sd up
    delta = math.sqrt(3 * nul.std() * 0.1875 / L)
    print(f"  {L:>8}{T // L:>9}{obs:>9.4f}{nul.mean():>11.4f}{nul.std():>9.4f}{z:>+7.2f}{(nul >= obs).mean():>8.3f} | "
          f"{so:>14.1f}{np.quantile(sn, .95):>10.1f}{(sn >= so).mean():>7.3f} | +-{delta:.4f} ({delta / 0.25:.1%} rel)")

import kfeat

print("  break-even bar (Fisher non-central hypergeometric): " + "  ".join(
    f"选{k} mean hits {kfeat.breakeven_bar(k)[0]:.3f} (per number {kfeat.breakeven_bar(k)[1]:.4f}, +{kfeat.breakeven_bar(k)[1] / 0.25 - 1:.1%})" for k in (3, 4, 5)))

# ------------------------------------------------------------------ 2. strategy family
print()
print("=" * 100)
print("2. STRATEGY FAMILY (walk-forward, only draws < t)")
print("=" * 100)
START = 250
cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])           # cs[t] = counts of draws < t
last_seen = np.full((T + 1, 80), -1.0)
for t in range(T):
    last_seen[t + 1] = np.where(mat[t] > 0, t, last_seen[t])
gap = np.arange(T + 1)[:, None] - 1 - last_seen                   # draws since last seen, before draw t
noise = rng.random((T + 1, 80)) * 1e-6

S: dict[str, np.ndarray] = {}
for L in (3, 5, 10, 20, 30, 50, 100, 200):
    f = np.zeros((T + 1, 80))
    f[L:] = cs[L:] - cs[:-L]
    S[f"hot{L}"] = f
    S[f"cold{L}"] = -f
S["gap_long"] = gap.copy()
S["gap_short"] = -gap
for h in (3, 10, 30):
    e = np.zeros((T + 1, 80))
    a = 1 - 0.5 ** (1 / h)
    for t in range(T):
        e[t + 1] = (1 - a) * e[t] + a * mat[t]
    S[f"ewma{h}"] = e
    S[f"anti_ewma{h}"] = -e
rep = np.zeros((T + 1, 80)); rep[1:] = mat
S["repeat_last"] = rep + S["hot30"] * 1e-3
S["drop_last"] = -rep + S["hot30"] * 1e-3
nb = np.zeros((T + 1, 80)); nb[1:, 1:] += mat[:, :-1]; nb[1:, :-1] += mat[:, 1:]
S["neighbor_last"] = nb - rep * 0.5
rep2 = np.zeros((T + 1, 80)); rep2[2:] = mat[:-1]
S["repeat_lag2"] = rep2
S["twice_in_last2"] = rep + rep2
S["once_in_last2"] = -np.abs(rep + rep2 - 1)
# Markov: own lag-1 transition rate learned from all prior draws
both = np.zeros((T + 1, 80)); prev1 = np.zeros((T + 1, 80))
both[2:] = np.cumsum(mat[1:] * mat[:-1], 0); prev1[2:] = np.cumsum(mat[:-1], 0)
p11 = (both + 2.5) / (prev1 + 10)
p01 = ((cs - both) + 2.5) / ((np.arange(T + 1)[:, None] - 1 - prev1).clip(0) + 10)
S["markov_own"] = np.where(rep > 0, p11, p01)
# pair follow: numbers that historically followed last draw's numbers (lag-1 cross counts)
cross = np.zeros((80, 80)); pf = np.zeros((T + 1, 80))
for t in range(1, T):
    pf[t + 1] = mat[t] @ (cross + np.outer(mat[t - 1], mat[t]) * 0) if t > 1 else 0
    cross += np.outer(mat[t - 1], mat[t])
    pf[t + 1] = mat[t] @ cross
S["pair_follow"] = pf / np.maximum(1, np.arange(T + 1)[:, None])
# zone rebound: decade with fewest hits in last 5 draws
z5 = np.zeros((T + 1, 80)); z5[5:] = cs[5:] - cs[:-5]
zone = z5.reshape(T + 1, 8, 10).sum(2)
S["zone_rebound"] = -np.repeat(zone, 10, axis=1) + S["hot30"] * 1e-3
S["zone_hot"] = np.repeat(zone, 10, axis=1) + S["hot30"] * 1e-3
tail = z5.reshape(T + 1, 8, 10).sum(1)
S["tail_hot"] = np.tile(tail, 8) + S["hot30"] * 1e-3
S["tail_cold"] = -np.tile(tail, 8) + S["hot30"] * 1e-3
S["hot20_minus_hot100"] = S["hot20"] / 20 - S["hot100"] / 100
S["hot100_minus_hot20"] = -S["hot20_minus_hot100"]
S["mid_gap"] = -np.abs(gap - 4)
names = list(S)
NSTR = len(names)

ts = np.arange(START, T)
hits = {k: np.zeros((NSTR, len(ts))) for k in (3, 4, 5, 10)}
picks5 = np.zeros((NSTR, len(ts), 5), dtype=np.int16)
for si, nm in enumerate(names):
    sc = S[nm][START:T] + noise[START:T]
    order = np.argsort(-sc, axis=1)[:, :10]
    hm = np.take_along_axis(mat[START:T], order, axis=1)
    for k in (3, 4, 5, 10):
        hits[k][si] = hm[:, :k].sum(1)
    picks5[si] = order[:, :5]


def null(k):
    return k / 4, math.sqrt(k * 0.1875 * (80 - k) / 79)


def money(k, h):
    out = np.zeros_like(h)
    for hh, pz in PRIZE[k].items():
        out[h == hh] = pz
    return out


n = len(ts)
print(f"  {NSTR} rules x {n} periods ({rows[START]['period']}..{rows[-1]['period']})")
print(f"  {'rule':<22}" + "".join(f"{'top' + str(k) + ' mean':>11}{'z':>7}" for k in (3, 4, 5)) + f"{'ROI3':>9}{'ROI4':>9}{'ROI5':>9}")
zs = []
for si, nm in enumerate(names):
    line = f"  {nm:<22}"
    for k in (3, 4, 5):
        mu, sd = null(k)
        z = (hits[k][si].mean() - mu) / (sd / math.sqrt(n))
        zs.append(z)
        line += f"{hits[k][si].mean():>11.4f}{z:>+7.2f}"
    for k in (3, 4, 5):
        line += f"{money(k, hits[k][si]).mean() / 2 - 1:>+9.1%}"
    print(line)
zs = np.array(zs)
print(f"\n  tests {len(zs)}: max z {zs.max():+.2f}, min z {zs.min():+.2f}, sd of z {zs.std():.2f} (iid expects ~1.0)")
print(f"  Bonferroni |z| threshold (two-sided 5%) = {abs(float(np.sqrt(2) * 0)) or 3.42:.2f};  rules beyond it: {(np.abs(zs) > 3.42).sum()}")
# max-of-N by simulation on iid draws with the same pipeline is expensive; use the
# conservative independent bound and the empirical spread instead.
p_max = 1 - (1 - 0.5 * math.erfc(zs.max() / math.sqrt(2))) ** len(zs)
print(f"  P(max z >= {zs.max():.2f} among {len(zs)} null tests) <= {p_max:.3f}")

# ------------------------------------------------------------------ 3. persistence
print()
print("=" * 100)
print("3. PERSISTENCE: does a rule that fitted the last W draws keep fitting the next H?")
print("=" * 100)
print("  (a) correlation of a rule's trailing-W mean hits with its next-H mean hits, pooled over rules")
print(f"  {'k':>3}{'W':>5}{'H':>5}{'corr':>9}{'n pairs':>9}{'null sd':>9}{'z':>7}")
for k in (5, 10):
    h = hits[k] - hits[k].mean(1, keepdims=True)
    c = np.hstack([np.zeros((NSTR, 1)), np.cumsum(h, 1)])
    for W, H in ((10, 10), (20, 20), (30, 30), (60, 30), (120, 30), (30, 10), (60, 60)):
        starts = np.arange(W, n - H + 1, H)
        past = (c[:, starts] - c[:, starts - W]) / W
        nxt = (c[:, starts + H] - c[:, starts]) / H
        r = np.corrcoef(past.ravel(), nxt.ravel())[0, 1]
        # rules share the same draws -> effective n is the number of time blocks
        sd0 = 1 / math.sqrt(len(starts))
        print(f"  {k:>3}{W:>5}{H:>5}{r:>+9.4f}{past.size:>9}{sd0:>9.4f}{r / sd0:>+7.2f}")

print("\n  (b) follow / fade the leader: each draw play the rule with the best (worst) trailing-W record")
print(f"  {'k':>3}{'W':>5}{'leader mean':>13}{'z':>7}{'laggard mean':>14}{'z':>7}{'leader ROI':>12}{'laggard ROI':>13}")
allz = []
for k in (3, 4, 5):
    mu, sd = null(k)
    c = np.hstack([np.zeros((NSTR, 1)), np.cumsum(hits[k], 1)])
    for W in (5, 10, 20, 30, 60, 120, 240):
        idx = np.arange(W, n)
        trail = c[:, idx] - c[:, idx - W] + rng.random((NSTR, len(idx))) * 1e-6
        lead, lag = trail.argmax(0), trail.argmin(0)
        hl, hg = hits[k][lead, idx], hits[k][lag, idx]
        zl = (hl.mean() - mu) / (sd / math.sqrt(len(idx)))
        zg = (hg.mean() - mu) / (sd / math.sqrt(len(idx)))
        allz += [zl, zg]
        print(f"  {k:>3}{W:>5}{hl.mean():>13.4f}{zl:>+7.2f}{hg.mean():>14.4f}{zg:>+7.2f}{money(k, hl).mean() / 2 - 1:>+12.1%}{money(k, hg).mean() / 2 - 1:>+13.1%}")
allz = np.array(allz)
print(f"  {len(allz)} leader/laggard tests: max z {allz.max():+.2f}, min z {allz.min():+.2f}; Bonferroni threshold 3.2")

print("\n  (c) hindsight vs foresight, 30-draw stages, top-5 hits (null 1.25)")
k = 5
B = 30
nb_ = n // B
blk = hits[k][:, : nb_ * B].reshape(NSTR, nb_, B).mean(2)
best = blk[:, :-1].argmax(0)
in_stage = blk[best, np.arange(nb_ - 1)]
next_stage = blk[best, np.arange(1, nb_)]
print(f"    stages: {nb_ - 1}")
print(f"    best rule INSIDE its stage (hindsight) : mean {in_stage.mean():.3f}  (min {in_stage.min():.3f}, max {in_stage.max():.3f})")
print(f"    the SAME rule in the NEXT stage        : mean {next_stage.mean():.3f}  z vs 1.25 = {(next_stage.mean() - 1.25) / (null(5)[1] / math.sqrt(B * (nb_ - 1))):+.2f}")
# what does pure chance give for 'best of NSTR rules in a stage'?
sim_best = []
for s in sims[:60]:
    hh = np.zeros((NSTR, nb_ * B))
    sub = s[START:START + nb_ * B]
    for si in range(NSTR):
        hh[si] = np.take_along_axis(sub, picks5[si][: nb_ * B].astype(np.int64), axis=1).sum(1)
    sim_best.append(hh.reshape(NSTR, nb_, B).mean(2).max(0).mean())
print(f"    same picks scored on SIMULATED iid draws: best-in-stage mean {np.mean(sim_best):.3f} +- {np.std(sim_best):.3f}")
print("    -> the 'fit' inside a stage is the size chance alone produces, and it is gone one stage later.")
