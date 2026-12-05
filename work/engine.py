"""Composite model v2 — walk-forward training engine (shared by the real run and the
planted-pattern sensitivity run).

Every score for draw t comes from a model fitted on draws < t only.  Models are refitted
every STEP draws (one stage), optionally on a trailing window (stage fitting).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

WF_START = 820          # first draw that gets a walk-forward score
MIN_ROW = 200           # earliest draw used for training (features need warm-up)
STEP = 30


def blocks(T: int, step: int = STEP):
    """(first, last+1) row ranges; the final block ends at row T, the next unseen draw."""
    for b in range(WF_START, T + 1, step):
        yield b, min(b + step, T + 1)


def walk_forward(X: np.ndarray, mat: np.ndarray, fit_predict, *, cols=None, window: int | None = None, step: int = STEP) -> np.ndarray:
    T = len(mat)
    cols = list(range(X.shape[2])) if cols is None else list(cols)
    out = np.full((T + 1, 80), np.nan, dtype=np.float32)
    for b, e in blocks(T, step):
        lo = MIN_ROW if window is None else max(MIN_ROW, b - window)
        Xa = X[lo:b][:, :, cols].reshape(-1, len(cols))
        Xp = X[b:e][:, :, cols].reshape(-1, len(cols))
        out[b:e] = np.asarray(fit_predict(Xa, mat[lo:b].reshape(-1), Xp, b - lo)).reshape(e - b, 80)
    return out


def lgb_binary(n_jobs: int = 6, **params):
    def run(Xa, ya, Xp, n_draws):
        model = lgb.LGBMClassifier(subsample=0.8, subsample_freq=1, n_jobs=n_jobs, verbose=-1, random_state=7, **params)
        return model.fit(Xa, ya).predict_proba(Xp)[:, 1]
    return run


def lgb_rank(n_jobs: int = 6, **params):
    def run(Xa, ya, Xp, n_draws):
        model = lgb.LGBMRanker(objective="lambdarank", lambdarank_truncation_level=20, subsample=0.8, subsample_freq=1,
                               n_jobs=n_jobs, verbose=-1, random_state=7, **params)
        return model.fit(Xa, ya.astype(int), group=[80] * n_draws).predict(Xp)
    return run


def logit(C: float = 0.02):
    def run(Xa, ya, Xp, n_draws):
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
        return LogisticRegression(C=C, max_iter=300).fit((Xa - mu) / sd, ya).decision_function((Xp - mu) / sd)
    return run


def online_logit(X: np.ndarray, mat: np.ndarray, lr: float) -> np.ndarray:
    """Per-draw SGD logistic regression: score draw t, then learn from it."""
    T, d = len(mat), X.shape[2]
    # standardise on every row before the first scored draw; a shorter reference leaves the
    # 730-draw frequency constant inside it, and its scale then explodes
    ref = X[MIN_ROW:WF_START].reshape(-1, d)
    Z = np.clip((X - ref.mean(0)) / (ref.std(0) + 1e-6), -8.0, 8.0)
    out = np.full((T + 1, 80), np.nan, dtype=np.float32)
    w, bias = np.zeros(d), np.log(1 / 3)
    for t in range(MIN_ROW, T + 1):
        s = Z[t] @ w + bias
        if t >= WF_START:
            out[t] = s
        if t < T:
            g = 1 / (1 + np.exp(-s)) - mat[t]
            w = w * (1 - lr * 0.01) - lr * (Z[t].T @ g) / 80
            bias -= lr * g.mean()
    return out
