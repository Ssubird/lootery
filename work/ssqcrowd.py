"""SSQ crowding library: features, ridge fit, prize rules (2026), shared by s4/s6/monitor.

crowd(winning six) = N2 / (tickets * P(6 reds) * 15/16); 1.0 = an average combination.
It measures people, not the draw, so it is learnable -- unlike number prediction.
"""
from __future__ import annotations

import math

import numpy as np

from common import load_ssq

RED_COMBOS = math.comb(33, 6)
OUTCOMES = RED_COMBOS * 16
PATTERN_NAMES = ["consec", "same_tail", "ac", "spread", "odd", "all<=31", "maxgap", "cnt<=12"]
DYNAMIC_NAMES = ["in_prev_draw", "hot5", "hot30", "omit_max", "omit_mean", "omit>=10", "omit>=20", "neighbor_prev"]
TRI = np.triu_indices(6, 1)


class History:
    """All draws plus the per-number state (recency, omission) before any draw index."""

    def __init__(self) -> None:
        self.rows = load_ssq()
        n = len(self.rows)
        self.mat = np.zeros((n, 33))
        for i, r in enumerate(self.rows):
            self.mat[i, np.array(r["reds"]) - 1] = 1
        self.cum = np.vstack([np.zeros((1, 33)), np.cumsum(self.mat, 0)])
        self.last = np.full((n + 1, 33), -1.0)
        for i in range(n):
            self.last[i + 1] = np.where(self.mat[i] > 0, i, self.last[i])
        self.blue_last = np.full((n + 1, 16), -1.0)
        for i, r in enumerate(self.rows):
            self.blue_last[i + 1] = self.blue_last[i]
            self.blue_last[i + 1, r["blue"] - 1] = i

    def state(self, t: int) -> dict[str, np.ndarray]:
        """Per-number state using only draws with index < t (t = len(rows) means 'now')."""
        prev = self.mat[t - 1] if t > 0 else np.zeros(33)
        nb = np.zeros(33)
        nb[1:] += prev[:-1]
        nb[:-1] += prev[1:]
        return {
            "prev": prev,
            "hot5": self.cum[t] - self.cum[max(0, t - 5)],
            "hot30": self.cum[t] - self.cum[max(0, t - 30)],
            "gap": t - 1 - self.last[t],
            "nb": (nb > 0).astype(float),
        }

    def blue_gap(self, t: int) -> np.ndarray:
        return t - 1 - self.blue_last[t]


def features(combos: np.ndarray, state: dict[str, np.ndarray]) -> np.ndarray:
    """(n, 6) ascending 1-based combos -> (n, 49): 33 number flags | 8 pattern | 8 dynamic."""
    v = np.asarray(combos, dtype=np.int64)
    n = len(v)
    X = np.zeros((n, 49))
    X[np.arange(n)[:, None], v - 1] = 1
    d = np.diff(v, axis=1)
    tails = v % 10
    gaps = np.sort(np.abs(v[:, :, None] - v[:, None, :])[:, TRI[0], TRI[1]], axis=1)
    X[:, 33] = (d == 1).sum(1)
    X[:, 34] = sum((tails[:, i] == tails[:, j]) for i in range(6) for j in range(i + 1, 6))
    X[:, 35] = 1 + (np.diff(gaps, axis=1) > 0).sum(1) - 5
    X[:, 36] = v[:, 5] - v[:, 0]
    X[:, 37] = (v % 2).sum(1)
    X[:, 38] = v[:, 5] <= 31
    X[:, 39] = d.max(1)
    X[:, 40] = (v <= 12).sum(1)
    g = state["gap"][v - 1]
    X[:, 41] = state["prev"][v - 1].sum(1)
    X[:, 42] = state["hot5"][v - 1].sum(1)
    X[:, 43] = state["hot30"][v - 1].sum(1)
    X[:, 44] = g.max(1)
    X[:, 45] = g.mean(1)
    X[:, 46] = (g >= 10).sum(1)
    X[:, 47] = (g >= 20).sum(1)
    X[:, 48] = state["nb"][v - 1].sum(1)
    return X


COLS = {"number": slice(0, 33), "number+pattern": slice(0, 41), "number+pattern+dynamic": slice(0, 49), "dynamic": slice(41, 49)}


def crowd(row: dict) -> float:
    return row["tiers"][1][0] / ((row["sales"] / 2) / RED_COMBOS * 15 / 16)


def dataset(hist: History):
    """Feature matrix, log crowd and period for every draw that has a measurable crowd."""
    X, y, per, idx = [], [], [], []
    for t, r in enumerate(hist.rows):
        if r["sales"] > 0 and r["tiers"][1][0] > 0:
            X.append(features(np.array([r["reds"]]), hist.state(t))[0])
            y.append(math.log(crowd(r)))
            per.append(r["period"])
            idx.append(t)
    return np.array(X), np.array(y), np.array(per), np.array(idx)


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def fit(X: np.ndarray, y: np.ndarray, lam: float):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return mu, sd, w, float(y.mean())


def predict(model, X: np.ndarray) -> np.ndarray:
    mu, sd, w, b = model
    return ((X - mu) / sd) @ w + b


def fit_cv(X: np.ndarray, y: np.ndarray, grid=(1, 10, 30, 100, 300, 1000)):
    """Ridge with lambda chosen on the last 20% of the (time-ordered) training rows."""
    cut = int(len(X) * 0.8)
    best = max(grid, key=lambda lam: spearman(predict(fit(X[:cut], y[:cut], lam), X[cut:]), y[cut:]))
    return fit(X, y, best), best


def blue_popularity(rows, cap: int = 30) -> dict[int, float]:
    """16 * share of tickets on each blue among tickets holding the winning reds."""
    out = {}
    for b in range(1, 17):
        g = [r for r in rows if r["blue"] == b and r["tiers"][1][0] > 0]
        n1 = sum(min(r["tiers"][0][0], cap) for r in g)
        n2 = sum(r["tiers"][1][0] for r in g)
        out[b] = 16 * n1 / (n1 + n2) if n1 + n2 else 1.0
    return out


# ---- 2026 prize rules (rules of 2026-01-29, in force from 2026014) ----------------------
def floating_fund(row: dict, special: bool) -> float:
    """当期浮动奖级奖金, recovered from tier 2 (25% of it normally, 80% in the 福运奖 period)."""
    n2, p2 = row["tiers"][1]
    return n2 * p2 / (0.80 if special else 0.25)


def tier1_prize(n_winners: int, fund: float, pool_before: float, special: bool) -> float:
    """Per-ticket tier-1 prize if n_winners share it (articles 17-19)."""
    if special:
        part1 = min(5e6, pool_before / n_winners)
    elif pool_before < 1e8:
        return min(5e6, (0.75 * fund + pool_before) / n_winners)
    else:
        part1 = min(5e6, (0.55 * fund + pool_before) / n_winners)
    return min(part1 + min(5e6, 0.20 * fund / n_winners), 1e8 / n_winners)


def is_special(row: dict) -> bool:
    """福运奖 period flag: the file's trailing count is non-zero while it runs."""
    return float(row["tail"][0].replace(",", "")) > 0
