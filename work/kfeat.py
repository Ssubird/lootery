"""KL8 modelling library: data with draw ORDER, causal features, scoring.

Row t of every feature array describes the state BEFORE draw t (only draws < t are used),
so X[t] may be used to predict draw t.  Row T (one past the end) is the next, unseen draw.
"""
from __future__ import annotations

import datetime as dt
from math import comb
from pathlib import Path

import numpy as np

RAW = Path(r"D:\lootery\rawdata")
PRIZE = {3: {3: 52, 2: 3}, 4: {4: 93, 3: 5, 2: 3}, 5: {5: 1000, 4: 20, 3: 3}}
HOLDOUT_FIRST_PERIOD = "2026001"   # everything from here on is sealed until the final test
WF_START = 820                      # first draw index that gets a walk-forward prediction


def load():
    """periods, dates, mat[T,80] (0/1), pos[T,80] (exit order 1..20, 0 = not drawn)."""
    rows = []
    for line in (RAW / "kl82_asc.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        f = line.split()
        if len(f) < 44 or not f[0].isdigit():
            continue
        nums = [int(v) for v in f[2:22]]
        if len(set(nums)) != 20:
            raise ValueError(f"bad row {f[0]}")
        if not all(v.isdigit() for v in f[22:42]):
            # the newest draw is published before its exit order ("-" placeholders): keep the
            # draw (its numbers are official) with a neutral order, so hit features stay exact
            # and only the order features of this one row are uninformative.
            rows.append((f[0], f[1], sorted(nums)))
            continue
        order = [int(v) for v in f[22:42]]
        if sorted(order) != sorted(nums):
            # the source has a few single-number typos in the order column; the sorted
            # column is the official result, so repair the one stray entry in place
            missing, stray = sorted(set(nums) - set(order)), sorted(set(order) - set(nums))
            if len(missing) != 1 or len(stray) != 1:
                raise ValueError(f"bad row {f[0]}")
            order[order.index(stray[0])] = missing[0]
        rows.append((f[0], f[1], order))
    rows.sort(key=lambda r: int(r[0]))
    T = len(rows)
    mat, pos = np.zeros((T, 80)), np.zeros((T, 80))
    for i, (_, _, order) in enumerate(rows):
        for k, n in enumerate(order, start=1):
            mat[i, n - 1] = 1
            pos[i, n - 1] = k
    periods = [r[0] for r in rows]
    dates = [dt.date.fromisoformat(r[1]) for r in rows]
    wd = np.array([d.weekday() for d in dates] + [(dates[-1] + dt.timedelta(days=1)).weekday()], dtype=float)
    return periods, dates, mat, pos, wd


def build(mat: np.ndarray, pos: np.ndarray, wd: np.ndarray):
    """Causal feature tensor X[T+1, 80, d] and the feature names."""
    T = len(mat)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])
    tt = np.arange(T + 1)[:, None]
    F: dict[str, np.ndarray] = {}

    def window(c, L):
        out = c / np.maximum(tt, 1)
        out = out.copy()
        out[L:] = (c[L:] - c[:-L]) / L
        return out

    for L in (3, 5, 10, 20, 30, 50, 100, 200):
        F[f"freq{L}"] = window(cs, L)
    F["freq_all"] = cs / np.maximum(tt, 1)
    for h in (3, 10, 30):
        e = np.full((T + 1, 80), 0.25)
        a = 1 - 0.5 ** (1 / h)
        for t in range(T):
            e[t + 1] = (1 - a) * e[t] + a * mat[t]
        F[f"ewma{h}"] = e

    def lag(arr, k, fill=0.0):
        out = np.full((T + 1,) + arr.shape[1:], fill)
        out[k:] = arr[: T + 1 - k]
        return out

    for k in range(1, 9):
        F[f"hit_lag{k}"] = lag(mat, k)

    gap, pgap, g5, streak = (np.zeros((T + 1, 80)) for _ in range(4))
    lastpos, mpos5 = np.zeros((T + 1, 80)), np.zeros((T + 1, 80))
    cur, prev, hist, run = np.full(80, 3.0), np.full(80, 3.0), np.full((80, 5), 3.0), np.zeros(80)
    lp, ph = np.full(80, 10.5), np.full((80, 5), 10.5)
    for t in range(T + 1):
        gap[t], pgap[t], g5[t], streak[t], lastpos[t], mpos5[t] = cur, prev, hist.mean(1), run, lp, ph.mean(1)
        if t == T:
            break
        h = mat[t] > 0
        hist[h] = np.roll(hist[h], 1, axis=1)
        hist[h, 0] = cur[h]
        prev = np.where(h, cur, prev)
        cur = np.where(h, 0.0, cur + 1)
        run = np.where(h, run + 1, 0.0)
        lp = np.where(h, pos[t], lp)
        ph[h] = np.roll(ph[h], 1, axis=1)
        ph[h, 0] = pos[t][h]
    F["gap"], F["gap_prev"], F["gap_mean5"], F["streak"] = gap, pgap, g5, streak
    F["gap_minus_mean5"] = gap - g5
    # --- exit ORDER features (new input: nobody modelled these before)
    F["order_last_draw"] = lag(pos, 1) / 20
    F["order_last_hit"] = lastpos / 20
    F["order_mean5"] = mpos5 / 20
    early, late = ((pos > 0) & (pos <= 5)).astype(float), (pos >= 16).astype(float)
    F["early_exit30"] = window(np.vstack([np.zeros((1, 80)), np.cumsum(early, 0)]), 30)
    F["late_exit30"] = window(np.vstack([np.zeros((1, 80)), np.cumsum(late, 0)]), 30)
    # --- geometry of the previous draw
    l1 = F["hit_lag1"]
    nb1, nb2 = np.zeros_like(l1), np.zeros_like(l1)
    nb1[:, 1:] += l1[:, :-1]; nb1[:, :-1] += l1[:, 1:]
    nb2[:, 2:] += l1[:, :-2]; nb2[:, :-2] += l1[:, 2:]
    F["nb1_last"], F["nb2_last"] = nb1, nb2
    grid = l1.reshape(T + 1, 8, 10)
    F["tail_last"] = np.tile(grid.sum(1), 8)
    F["decade_last"] = np.repeat(grid.sum(2), 10, axis=1)
    g5d = (F["freq5"] * 5).reshape(T + 1, 8, 10)
    F["tail_5"] = np.tile(g5d.sum(1), 8)
    F["decade_5"] = np.repeat(g5d.sum(2), 10, axis=1)
    # --- lag-1 follow score learnt causally: P(n at s+1 | m at s) summed over m in the last draw
    pf = np.zeros((T + 1, 80))
    cross, rowc = np.zeros((80, 80)), np.zeros(80)
    for t in range(1, T + 1):
        if t >= 2:
            cross += np.outer(mat[t - 2], mat[t - 1])
            rowc += mat[t - 2]
        pf[t] = mat[t - 1] @ (cross / np.maximum(rowc, 1)[:, None]) - 5.0
    F["pair_follow"] = pf
    # --- draw-level context (same for all 80 numbers)
    nums = np.arange(1, 81)
    ctx = {
        "ctx_sum": lag((mat * nums).sum(1, keepdims=True) / 810, 1, 1.0),
        "ctx_odd": lag(mat[:, ::2].sum(1, keepdims=True) / 10, 1, 1.0),
        "ctx_small": lag(mat[:, :40].sum(1, keepdims=True) / 10, 1, 1.0),
        "ctx_zone_max": lag(mat.reshape(T, 8, 10).sum(2).max(1, keepdims=True) / 5, 1, 1.0),
    }
    rep = np.zeros((T, 1))
    rep[1:, 0] = (mat[1:] * mat[:-1]).sum(1) / 5
    ctx["ctx_repeat"] = lag(rep, 1, 1.0)
    for k, v in ctx.items():
        F[k] = np.repeat(v, 80, axis=1)
    F["weekday"] = np.repeat(wd[:, None] / 6, 80, axis=1)
    F["num"] = np.repeat(nums[None, :] / 80, T + 1, axis=0)
    F["num_tail"] = np.repeat((nums % 10)[None, :] / 9, T + 1, axis=0)
    F["num_decade"] = np.repeat(((nums - 1) // 10)[None, :] / 7, T + 1, axis=0)
    names = list(F)
    return np.stack([F[k] for k in names], axis=2).astype(np.float32), names


def synthetic(kind: str, T: int):
    """Simulated draws with a PLANTED pattern (same generator and seed as m1_train).

    stage: every 30 draws a fresh set of 10 numbers runs hot (p ~ 0.30 instead of 0.25)
    ball : 8 fixed numbers are permanently favoured (p ~ 0.29)
    """
    rng = np.random.default_rng(99)
    logw = np.zeros((T, 80))
    if kind == "stage":
        for s in range(0, T, 30):
            logw[s:s + 30, rng.choice(80, 10, replace=False)] = np.log(1.33)
    elif kind == "ball":
        logw[:, rng.choice(80, 8, replace=False)] = np.log(1.26)
    else:
        raise ValueError(kind)
    key = logw + rng.gumbel(size=(T, 80))
    order = np.argsort(-key, axis=1)[:, :20]
    mat, pos = np.zeros((T, 80)), np.zeros((T, 80))
    for k in range(20):
        mat[np.arange(T), order[:, k]] = 1
        pos[np.arange(T), order[:, k]] = k + 1
    return mat, pos, logw


# ---------------------------------------------------------------- scoring
def null_stats(k: int):
    return k / 4, float(np.sqrt(k * 0.1875 * (80 - k) / 79))


def topk_hits(score: np.ndarray, mat: np.ndarray, idx: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Hits of the k highest-scored numbers for each draw index (random tie-break)."""
    s = score[idx] + np.random.default_rng(seed).random((len(idx), 80)) * 1e-9
    top = np.argsort(-s, axis=1)[:, :k]
    return np.take_along_axis(mat[idx], top, axis=1).sum(1)


def roi(k: int, hits: np.ndarray) -> float:
    pay = np.zeros(len(hits))
    for h, v in PRIZE[k].items():
        pay[hits == h] = v
    return float(pay.mean() / 2 - 1)


def breakeven_bar(k: int) -> tuple[float, float]:
    """Mean hits of a k-pick (and per-number rate) at which 选k breaks even.

    Fisher non-central hypergeometric: the picked numbers are omega times as likely.
    """
    def ev_mean(om):
        w = np.array([comb(k, h) * comb(80 - k, 20 - h) * om ** h for h in range(k + 1)], dtype=float)
        p = w / w.sum()
        return sum(p[h] * PRIZE[k].get(h, 0) for h in range(k + 1)), float((p * np.arange(k + 1)).sum())
    lo, hi = 1.0, 5.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ev_mean(mid)[0] < 2 else (lo, mid)
    m = ev_mean(lo)[1]
    return m, m / k


def summarize(name: str, score: np.ndarray, mat: np.ndarray, idx: np.ndarray) -> dict:
    out = {"name": name, "n": int(len(idx))}
    for k in (3, 4, 5, 10, 20):
        h = topk_hits(score, mat, idx, k)
        mu, sd = null_stats(k)
        out[f"hit{k}"] = float(h.mean())
        out[f"z{k}"] = float((h.mean() - mu) / (sd / np.sqrt(len(idx))))
        if k in PRIZE:
            out[f"roi{k}"] = roi(k, h)
    return out


def rank01(score: np.ndarray) -> np.ndarray:
    """Per-draw rank normalisation to [0,1] (keeps NaN rows NaN)."""
    out = np.full(score.shape, np.nan)
    ok = ~np.isnan(score).any(1)
    out[ok] = np.argsort(np.argsort(score[ok], axis=1), axis=1) / 79.0
    return out
