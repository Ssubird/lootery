"""M1: classical + boosted models, strict walk-forward, stage-adaptive variants.

Every prediction for draw t comes from a model fitted only on draws < t.

  logit_exp / logit_roll300   regularised logistic regression (all history / last 300 draws)
  online_logit_*              per-draw SGD logistic: re-fits itself after EVERY draw (pure 阶段性)
  lgb_exp                     gradient boosting, all history
  lgb_roll300 / lgb_roll600   gradient boosting on the current stage only
  lgb_decay                   gradient boosting, exponentially recency-weighted
  lgb_rank                    LambdaRank: learns the per-draw ordering directly

--synthetic stage|ball  runs the same code on simulated draws with a PLANTED pattern, to
show what size of pattern this pipeline is able to find.
"""
from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

import kfeat

ap = argparse.ArgumentParser()
ap.add_argument("--synthetic", default="none")
ap.add_argument("--retrain", type=int, default=25)
ap.add_argument("--out", default=r"D:\lootery\work\preds_m1.npz")
args = ap.parse_args()

periods, dates, mat, pos, wd = kfeat.load()
T = len(mat)
if args.synthetic != "none":
    rng = np.random.default_rng(99)
    logw = np.zeros((T, 80))
    if args.synthetic == "stage":      # every 30 draws a fresh set of 10 numbers runs hot (p ~ 0.30)
        for s in range(0, T, 30):
            logw[s:s + 30, rng.choice(80, 10, replace=False)] = np.log(1.33)
    elif args.synthetic == "ball":     # 8 fixed numbers are permanently favoured (p ~ 0.29)
        logw[:, rng.choice(80, 8, replace=False)] = np.log(1.26)
    key = logw + rng.gumbel(size=(T, 80))
    order = np.argsort(-key, axis=1)[:, :20]
    mat, pos = np.zeros((T, 80)), np.zeros((T, 80))
    for k in range(20):
        mat[np.arange(T), order[:, k]] = 1
        pos[np.arange(T), order[:, k]] = k + 1
    hot = logw > 0
    print(f"synthetic={args.synthetic}: planted numbers hit rate {mat[hot].mean():.4f}, others {mat[~hot].mean():.4f}")

X, names = kfeat.build(mat, pos, wd)
d = X.shape[2]
print(f"draws {T}, features {d}, walk-forward from index {kfeat.WF_START} ({periods[kfeat.WF_START]}), retrain every {args.retrain}")

LGB = dict(n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, n_jobs=14, verbose=-1, random_state=7)
preds = {n: np.full((T + 1, 80), np.nan, dtype=np.float32) for n in
         ("logit_exp", "logit_roll300", "lgb_exp", "lgb_roll300", "lgb_roll600", "lgb_decay", "lgb_rank")}


def flat(lo, hi):
    return X[lo:hi].reshape(-1, d), mat[lo:hi].reshape(-1)


t0 = time.time()
for b in range(kfeat.WF_START, T + 1, args.retrain):
    e = min(b + args.retrain, T + 1)
    Xp = X[b:e].reshape(-1, d)
    Xa, ya = flat(200, b)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6

    def put(name, s):
        preds[name][b:e] = np.asarray(s, dtype=np.float32).reshape(e - b, 80)

    put("logit_exp", LogisticRegression(C=0.02, max_iter=300).fit((Xa - mu) / sd, ya).decision_function((Xp - mu) / sd))
    Xr, yr = flat(b - 300, b)
    put("logit_roll300", LogisticRegression(C=0.02, max_iter=300).fit((Xr - mu) / sd, yr).decision_function((Xp - mu) / sd))
    put("lgb_exp", lgb.LGBMClassifier(**LGB).fit(Xa, ya).predict_proba(Xp)[:, 1])
    put("lgb_roll300", lgb.LGBMClassifier(**{**LGB, "min_child_samples": 100}).fit(Xr, yr).predict_proba(Xp)[:, 1])
    X6, y6 = flat(b - 600, b)
    put("lgb_roll600", lgb.LGBMClassifier(**{**LGB, "min_child_samples": 150}).fit(X6, y6).predict_proba(Xp)[:, 1])
    w = np.repeat(np.exp(-(b - 1 - np.arange(200, b)) / 300.0), 80)
    put("lgb_decay", lgb.LGBMClassifier(**LGB).fit(Xa, ya, sample_weight=w).predict_proba(Xp)[:, 1])
    put("lgb_rank", lgb.LGBMRanker(**LGB, objective="lambdarank", lambdarank_truncation_level=20)
        .fit(Xa, ya.astype(int), group=[80] * (b - 200)).predict(Xp))
    if (b - kfeat.WF_START) % 250 == 0:
        print(f"  block {b:>5} ({periods[min(b, T - 1)]}) done, {time.time() - t0:.0f}s", flush=True)

# online logistic: predict draw t, then take one gradient step on it
Xb, _ = flat(200, 700)
mu0, sd0 = Xb.mean(0), Xb.std(0) + 1e-6
Z = (X - mu0) / sd0
for lr in (0.002, 0.02):
    name = f"online_logit_{lr}"
    preds[name] = np.full((T + 1, 80), np.nan, dtype=np.float32)
    wv, bias = np.zeros(d), np.log(1 / 3)
    for t in range(200, T + 1):
        s = Z[t] @ wv + bias
        if t >= kfeat.WF_START:
            preds[name][t] = s
        if t < T:
            g = 1 / (1 + np.exp(-s)) - mat[t]
            wv = wv * (1 - lr * 0.01) - lr * (Z[t].T @ g) / 80
            bias -= lr * g.mean()

np.savez_compressed(args.out, names=np.array(list(preds)), **preds)
idx = np.arange(kfeat.WF_START, T)
if args.synthetic != "none":
    print(f"\n  planted-pattern check over {len(idx)} walk-forward draws (null top-5 = 1.25, break-even bar = {kfeat.breakeven_bar(5)[0]:.3f})")
    oracle = np.zeros((T + 1, 80)); oracle[:T] = logw
    res = [kfeat.summarize("ORACLE (knows the planted numbers)", oracle, mat, idx)] + [kfeat.summarize(n, p, mat, idx) for n, p in preds.items()]
    for r in res:
        print(f"    {r['name']:<36} top5 {r['hit5']:.4f} z {r['z5']:+6.2f}   top3 {r['hit3']:.4f} z {r['z3']:+6.2f}   选5 ROI {r['roi5']:+7.1%}")
print(f"saved {args.out}  total {time.time() - t0:.0f}s")
