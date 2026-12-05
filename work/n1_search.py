"""N1: exhaustive rule search on top of the project's components, with a calibrated null.

Signals   every causal per-number signal available: the project's 命盘 / 数据线 blocks
          (projfeat), 40 history / exit-order features (kfeat) and three calendar blocks.
Rules     A  every signal, both directions
          B  every pair of signals (sum and difference), both directions
          C  random sparse combinations of 3-5 signals with integer weights
          D  gated rules: keep the half of the numbers that signal A favours, rank by B
Protocol  development = draws before 2026001 (selection happens here only)
          sealed      = 2026 (scored once, for whatever development selected)
Stage fit each 30-draw stage plays the rule that was best over the trailing W draws
          (best-of-N), and a genetic algorithm re-evolves a weight vector on the trailing
          120 draws for every stage.
Null      the WHOLE pipeline is repeated on simulated fair draws (same calendar, same 命盘
          energies), so "best of N" is compared with what best-of-N looks like when there
          is nothing to find (White 2000, reality check for data snooping).
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

import kfeat
import projfeat

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--nulls", type=int, default=12)
ap.add_argument("--random-rules", type=int, default=6000)
ap.add_argument("--gated-rules", type=int, default=2500)
args = ap.parse_args()

periods, dates, mat, pos, wd = kfeat.load()
rows = projfeat.load_rows()
keep = min(len(periods), len(rows))
if [str(r["period"]) for r in rows[:keep]] != periods[:keep]:
    raise SystemExit("project predict data and the draw file disagree on periods")
periods, dates, mat, pos, rows = periods[:keep], dates[:keep], mat[:keep], pos[:keep], rows[:keep]
wd = wd[:keep + 1]
T = keep
LO = 400
H0 = periods.index(kfeat.HOLDOUT_FIRST_PERIOD)
SD5 = kfeat.null_stats(5)[1]
STAGE = 30


def bank(m: np.ndarray, p: np.ndarray, seed: int):
    """Rank-normalised signals, float32 (S, T, 80)."""
    X, names = kfeat.build(m, p, wd)
    use = [j for j, n in enumerate(names) if not n.startswith("ctx_") and n != "weekday"]
    signals = [X[:T, :, j].astype(np.float64) for j in use]
    labels = [names[j] for j in use]
    for name, value in projfeat.components(m, rows, dates).items():
        signals.append(value)
        labels.append(name)
    noise = np.random.default_rng(seed).random((T, 80)) * 1e-7
    R = np.empty((len(signals), T, 80), dtype=np.float32)
    for i, s in enumerate(signals):
        R[i] = np.argsort(np.argsort(s + noise, axis=1), axis=1) / 79.0
    return labels, R


def make_rules(S: int, seed: int = 20261127):
    rng = np.random.default_rng(seed)
    rules = []                                           # (signal idx, weights, gate, gate side)
    for a in range(S):
        for sign in (1.0, -1.0):
            rules.append(((a,), (sign,), -1, False))
    for a in range(S):
        for b in range(a + 1, S):
            for wb in (1.0, -1.0):
                for sign in (1.0, -1.0):
                    rules.append(((a, b), (sign, sign * wb), -1, False))
    for _ in range(args.random_rules):
        k = int(rng.integers(3, 6))
        idx = tuple(int(v) for v in rng.choice(S, k, replace=False))
        rules.append((idx, tuple(float(v) for v in rng.choice([-2.0, -1.0, 1.0, 2.0], k)), -1, False))
    for _ in range(args.gated_rules):
        a, b = (int(v) for v in rng.choice(S, 2, replace=False))
        rules.append(((b,), (float(rng.choice([-1.0, 1.0])),), a, bool(rng.integers(2))))
    return rules


def evaluate(R: np.ndarray, m: np.ndarray, rules):
    """Hits of each rule's top 3/4/5 on every draw from LO on (int8 arrays)."""
    Rw, M = R[:, LO:], m[LO:].astype(np.int8)
    n = len(rules)
    H = np.zeros((3, n, T - LO), dtype=np.int8)
    for r, (idx, w, gate, side) in enumerate(rules):
        s = w[0] * Rw[idx[0]]
        for j in range(1, len(idx)):
            s = s + w[j] * Rw[idx[j]]
        if gate >= 0:
            s = s + 100.0 * ((Rw[gate] >= 0.5) if side else (Rw[gate] < 0.5))
        top = np.argpartition(-s, (2, 3, 4), axis=1)[:, :5]
        h = np.take_along_axis(M, top, axis=1)
        H[0, r], H[1, r], H[2, r] = h[:, :3].sum(1), h[:, :4].sum(1), h.sum(1)
    return H


def ga(Rw: np.ndarray, M: np.ndarray, rng, pop: int = 48, gens: int = 12, start=None) -> np.ndarray:
    """Evolve a weight vector over the signals to maximise mean top-5 hits on (Rw, M)."""
    S = Rw.shape[0]

    def fitness(W):
        score = np.tensordot(W.astype(np.float32), Rw, axes=(1, 0))
        top = np.argpartition(-score, 4, axis=2)[:, :, :5]
        return np.take_along_axis(np.broadcast_to(M, score.shape), top, axis=2).sum(2).mean(1)

    W = np.zeros((pop, S))
    for i in range(pop):
        on = rng.choice(S, int(rng.integers(2, 7)), replace=False)
        W[i, on] = rng.standard_normal(len(on))
    if start is not None:
        W[0] = start
    for _ in range(gens):
        fit = fitness(W)
        order = np.argsort(-fit)
        elite = W[order[:8]]
        children = []
        while len(children) < pop - len(elite):
            a = W[max(rng.choice(pop, 3, replace=False), key=lambda i: fit[i])]
            b = W[max(rng.choice(pop, 3, replace=False), key=lambda i: fit[i])]
            child = np.where(rng.random(S) < 0.5, a, b)
            child = child + (rng.random(S) < 0.15) * rng.standard_normal(S) * 0.5
            child[rng.random(S) < 0.05] = 0.0
            children.append(child)
        W = np.vstack([elite, np.array(children)])
    return W[int(np.argmax(fitness(W)))]


def top5(w: np.ndarray, Rw: np.ndarray, M: np.ndarray) -> np.ndarray:
    score = np.tensordot(w.astype(np.float32), Rw, axes=(0, 0))
    return np.take_along_axis(M, np.argpartition(-score, 4, axis=1)[:, :5], axis=1).sum(1)


def run(m: np.ndarray, p: np.ndarray, seed: int, rules, with_names: bool = False):
    labels, R = bank(m, p, seed)
    H = evaluate(R, m, rules)
    dev, test = slice(0, H0 - LO), slice(H0 - LO, T - LO)
    n_dev, n_test = H0 - LO, T - H0
    out = {}
    for ki, k in enumerate((3, 4, 5)):
        mu, sd = kfeat.null_stats(k)
        zdev = (H[ki, :, dev].mean(1) - mu) / (sd / np.sqrt(n_dev))
        ztest = (H[ki, :, test].mean(1) - mu) / (sd / np.sqrt(n_test))
        order = np.argsort(-zdev)
        out[k] = {"max_dev_z": float(zdev[order[0]]), "best_dev_mean": float(H[ki, order[0], dev].mean()),
                  "best_sealed_mean": float(H[ki, order[0], test].mean()), "best_sealed_z": float(ztest[order[0]]),
                  "top10_sealed_mean": float(H[ki, order[:10], test].mean()), "top100_sealed_mean": float(H[ki, order[:100], test].mean()),
                  "n_z25": int((zdev >= 2.5).sum()), "n_z30": int((zdev >= 3.0).sum()), "corr_dev_sealed": float(np.corrcoef(zdev, ztest)[0, 1]),
                  "best_rule": order[0]}
    H5 = H[2].astype(np.float32)
    cum = np.hstack([np.zeros((len(rules), 1), dtype=np.float32), np.cumsum(H5, axis=1)])
    starts = np.arange(480 - LO, T - LO - STAGE + 1, STAGE)
    stage = {}
    for W in (30, 60, 120, 240):
        ok = starts[starts >= W]
        best = np.argmax(cum[:, ok] - cum[:, ok - W], axis=0)
        inside = (cum[best, ok] - cum[best, ok - W]) / W
        nxt = (cum[best, ok + STAGE] - cum[best, ok]) / STAGE
        stage[W] = (float(inside.mean()), float(nxt.mean()), len(ok))
    out["stage"] = stage
    rng = np.random.default_rng(seed + 1)
    M8, Rw = m[LO:].astype(np.int8), R[:, LO:]
    hits, carry = [], None
    for b in starts[starts >= 120]:
        carry = ga(Rw[:, b - 120:b], M8[b - 120:b], rng, start=carry)
        hits.append(top5(carry, Rw[:, b:b + STAGE], M8[b:b + STAGE]).mean())
    out["ga_stage"] = float(np.mean(hits))
    cut = int(n_dev * 0.7)
    w = ga(Rw[:, :cut], M8[:cut], rng, pop=64, gens=30)
    out["ga_global"] = (float(top5(w, Rw[:, :cut], M8[:cut]).mean()), float(top5(w, Rw[:, cut:n_dev], M8[cut:n_dev]).mean()),
                        float(top5(w, Rw[:, n_dev:], M8[n_dev:]).mean()))
    if with_names:
        out["labels"] = labels
    return out


def describe(rule, labels) -> str:
    idx, w, gate, side = rule
    text = " ".join(f"{'+' if v > 0 else '-'}{abs(v):g}·{labels[i]}" for i, v in zip(idx, w))
    return text + (f"  |仅在[{labels[gate]}]{'高' if side else '低'}的一半号码中" if gate >= 0 else "")


t0 = time.time()
labels0, _ = bank(mat, pos, 0)
rules = make_rules(len(labels0))
print(f"signals {len(labels0)}; rules {len(rules):,}; development {periods[LO]}..{periods[H0 - 1]} ({H0 - LO} draws); sealed {periods[H0]}..{periods[-1]} ({T - H0} draws)")
real = run(mat, pos, 0, rules, with_names=True)
print(f"real data done in {time.time() - t0:.0f}s", flush=True)
nulls = []
for i in range(args.nulls):
    sim_mat = np.zeros((T, 80))
    sim_pos = np.zeros((T, 80))
    order = np.argsort(np.random.default_rng(1000 + i).random((T, 80)), axis=1)[:, :20]
    for k in range(20):
        sim_mat[np.arange(T), order[:, k]] = 1
        sim_pos[np.arange(T), order[:, k]] = k + 1
    nulls.append(run(sim_mat, sim_pos, 100 + i, rules))
    print(f"  fair-draw history {i + 1}/{args.nulls} done, {time.time() - t0:.0f}s", flush=True)


def null_of(getter):
    v = np.array([getter(n) for n in nulls])
    return v.mean(), np.quantile(v, 0.05), np.quantile(v, 0.95), v


bar5 = kfeat.breakeven_bar(5)[0]
print()
print("=" * 112)
print(f"A. BEST OF {len(rules):,} RULES   (real data vs {args.nulls} fair-draw histories put through the identical search)")
print("=" * 112)
print(f"  {'':<44}{'real':>10}   {'fair draws: mean':>18}{'5%..95%':>20}{'share of fair histories >= real':>34}")
for k in (3, 4, 5):
    r = real[k]
    for label, key, fmt in ((f"选{k}: best development z", "max_dev_z", "+.2f"), (f"选{k}: rules with development z >= 2.5", "n_z25", "d"),
                            (f"选{k}: the development-best rule in 2026 (hits)", "best_sealed_mean", ".3f"),
                            (f"选{k}: top-100 development rules in 2026 (hits)", "top100_sealed_mean", ".3f"),
                            (f"选{k}: corr(development z, 2026 z) across rules", "corr_dev_sealed", "+.3f")):
        mean, q5, q95, v = null_of(lambda n, k=k, key=key: n[k][key])
        print(f"  {label:<44}{format(r[key], fmt):>10}   {mean:>18.3f}{f'{q5:.3f}..{q95:.3f}':>20}{(v >= r[key]).mean():>34.0%}")
    mu = kfeat.null_stats(k)[0]
    print(f"      fair value {mu:.2f}; break-even {kfeat.breakeven_bar(k)[0]:.3f}; development-best rule: {describe(rules[r['best_rule']], real['labels'])}  (development mean {r['best_dev_mean']:.3f})")

print()
print("=" * 112)
print("B. STAGE FITTING AT SCALE: every 30 draws play the rule that fitted the trailing W draws best (选5 hits; fair 1.25)")
print("=" * 112)
print(f"  {'trailing W':>11}{'stages':>8}{'fit inside the window':>24}{'same rule, next 30 draws':>27}   {'fair draws: inside':>20}{'next':>8}{'next 5%..95%':>18}")
for W in (30, 60, 120, 240):
    inside, nxt, n = real["stage"][W]
    mi, *_ = null_of(lambda nn, W=W: nn["stage"][W][0])
    mn, q5, q95, _ = null_of(lambda nn, W=W: nn["stage"][W][1])
    print(f"  {W:>11}{n:>8}{inside:>24.3f}{nxt:>27.3f}   {mi:>20.3f}{mn:>8.3f}{f'{q5:.3f}..{q95:.3f}':>18}")
print(f"  (break-even needs {bar5:.3f})")

print()
print("=" * 112)
print("C. GENETIC ALGORITHM over all signal weights (选5 hits; fair 1.25)")
print("=" * 112)
mean, q5, q95, _ = null_of(lambda n: n["ga_stage"])
print(f"  re-evolved every stage on the trailing 120 draws, played on the next 30: real {real['ga_stage']:.3f}   fair draws {mean:.3f} ({q5:.3f}..{q95:.3f})")
tr, va, se = real["ga_global"]
for label, i in (("fitted on the first 70% of development", 0), ("next 30% of development (unseen)", 1), ("2026 (sealed)", 2)):
    mean, q5, q95, _ = null_of(lambda n, i=i: n["ga_global"][i])
    print(f"  one global GA fit — {label:<40} real {real['ga_global'][i]:.3f}   fair draws {mean:.3f} ({q5:.3f}..{q95:.3f})")
print(f"\ntotal {time.time() - t0:.0f}s")
