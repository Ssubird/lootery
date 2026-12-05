"""T4: can THIS training pipeline find a pattern when one exists — and how small?

Simulated draws with a planted pattern go through the same features (kfeat2) and the same
walk-forward engine as the real data.  The 命盘 scenarios reuse the real calendar and the
project's real 命盘 rows, so they answer: "if 日干 really moved the numbers by this much,
would the model have found it?"

  mingpan   each 日干 favours its own 8 numbers
  stage     every 30 draws a fresh set of 10 numbers runs hot
  ball      8 fixed numbers are permanently favoured
`odds` 1.33 lifts a favoured number from 0.25 to about 0.30; 1.15 to about 0.275.
"""
from __future__ import annotations

import sys
import time

import numpy as np

import engine
import kfeat
import kfeat2

sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time()
D = kfeat2.load()
T = len(D["mat"])
stems = [r["daily_energy"]["stem"] for r in D["chart"]][:T]
idx = np.arange(engine.WF_START, T)
BAR5 = kfeat.breakeven_bar(5)[0]


def planted(kind: str, odds: float, seed: int):
    rng = np.random.default_rng(seed)
    logw = np.zeros((T, 80))
    if kind == "mingpan":
        fav = {s: rng.choice(80, 8, replace=False) for s in sorted(set(stems))}
        for t, s in enumerate(stems):
            logw[t, fav[s]] = np.log(odds)
    elif kind == "stage":
        for a in range(0, T, 30):
            logw[a:a + 30, rng.choice(80, 10, replace=False)] = np.log(odds)
    elif kind == "ball":
        logw[:, rng.choice(80, 8, replace=False)] = np.log(odds)
    order = np.argsort(-(logw + rng.gumbel(size=(T, 80))), axis=1)[:, :20]
    mat, pos = np.zeros((T, 80)), np.zeros((T, 80))
    for k in range(20):
        mat[np.arange(T), order[:, k]] = 1
        pos[np.arange(T), order[:, k]] = k + 1
    return mat, pos, logw


LGB = dict(n_estimators=120, learning_rate=0.05, num_leaves=15, min_child_samples=300, colsample_bytree=0.8, reg_lambda=10.0)
print(f"walk-forward on draws {engine.WF_START}..{T - 1} ({len(idx)} draws); no information: AUC 0.5000, 选5 1.250; break-even 选5 {BAR5:.3f}")
print(f"  {'planted pattern':<26}{'favoured rate':>14} | {'ORACLE 选5':>11} | " + "".join(f"{n:>22}" for n in ("logit", "lgb all history", "lgb last 400", "lgb rank", "mean of the four")))
print(f"  {'':<26}{'':>14} | {'':>11} | " + "".join(f"{'AUC z':>12}{'选5':>10}" for _ in range(5)))
for kind, odds in (("mingpan", 1.33), ("mingpan", 1.15), ("stage", 1.33), ("ball", 1.26), ("ball", 1.12), ("none", 1.0)):
    mat, pos, logw = planted(kind, odds, 5)
    X, names, groups, _ = kfeat2.build(D, mat=mat, pos=pos, external=False)
    S = {
        "logit": engine.walk_forward(X, mat, engine.logit(0.02)),
        "lgb_all": engine.walk_forward(X, mat, engine.lgb_binary(n_jobs=12, **LGB)),
        "lgb_w400": engine.walk_forward(X, mat, engine.lgb_binary(n_jobs=12, **{**LGB, "min_child_samples": 100}), window=400),
        "lgb_rank": engine.walk_forward(X, mat, engine.lgb_rank(n_jobs=12, **LGB)),
    }
    S["mean"] = np.mean([kfeat.rank01(s) for s in S.values()], axis=0)
    oracle = np.zeros((T + 1, 80))
    oracle[:T] = logw
    line = f"  {kind + ' odds ' + format(odds, '.2f'):<26}{(mat[logw > 0].mean() if (logw > 0).any() else 0.25):>14.3f} | {kfeat.topk_hits(oracle, mat, idx, 5).mean():>11.3f} | "
    for s in S.values():
        line += f"{kfeat2.auc_z(kfeat2.auc_per_draw(s, mat, idx))[1]:>+12.2f}{kfeat.topk_hits(s, mat, idx, 5).mean():>10.3f}"
    print(line + f"   [{time.time() - t0:.0f}s]", flush=True)
