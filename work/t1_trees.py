"""T1: tree / linear base learners with a hyper-parameter search (walk-forward, refit every stage).

Search space: objective (binary / LambdaRank), trees, depth, learning rate, regularisation,
feature group subset, and the training window (all history ... the last 200 draws = pure
stage fitting).  Only DEVELOPMENT draws (before 2026001) are reported here; 2026 stays sealed
until t4.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import engine
import kfeat
import kfeat2

sys.stdout.reconfigure(encoding="utf-8")
BUDGET_SECONDS = 470
t0 = time.time()
D = kfeat2.load()
X, names, groups, _ = kfeat2.build(D)
mat, periods = D["mat"], D["periods"]
T = len(mat)
H0 = periods.index(kfeat.HOLDOUT_FIRST_PERIOD)
dev = np.arange(engine.WF_START, H0)
print(f"draws {T} (..{periods[-1]}), target {D['target']}, features {X.shape[2]} {dict((g, len(v)) for g, v in groups.items())}")

SETS = {
    "all": list(range(X.shape[2])),
    "base": groups["base"],
    "project": groups["mingpan"] + groups["window"] + groups["calendar"],
    "new": groups["mingpan"] + groups["calendar"] + groups["window"] + groups["long"] + groups["crowd"] + groups["ssq"],
}
rng = np.random.default_rng(20261127)
configs = []
for i in range(18):
    configs.append({
        "objective": str(rng.choice(["binary", "binary", "rank"])),
        "n_estimators": int(rng.choice([60, 120, 200])), "learning_rate": float(rng.choice([0.02, 0.05])),
        "num_leaves": int(rng.choice([7, 15, 31])), "min_child_samples": int(rng.choice([100, 300, 800])),
        "colsample_bytree": float(rng.choice([0.5, 0.8])), "reg_lambda": float(rng.choice([1.0, 10.0, 50.0])),
        "features": str(rng.choice(list(SETS))), "window": [None, 800, 400, 200][int(rng.integers(4))],
    })

preds, meta = {}, {}


def report(name: str, s: np.ndarray, extra: str = "") -> None:
    auc, z = kfeat2.auc_z(kfeat2.auc_per_draw(s, mat, dev))
    h5 = kfeat.topk_hits(s, mat, dev, 5).mean()
    print(f"  {name:<14} dev AUC {auc:.4f} (z {z:+.2f})  top5 {h5:.3f}  {extra}  [{time.time() - t0:.0f}s]", flush=True)


print(f"development {periods[engine.WF_START]}..{periods[H0 - 1]} ({len(dev)} draws); uninformative: AUC 0.5000, top5 1.250")
for C, window in ((0.02, None), (0.02, 300), (1.0, None)):
    name = f"logit_C{C}_w{window or 'all'}"
    preds[name] = engine.walk_forward(X, mat, engine.logit(C), window=window)
    meta[name] = {"kind": "logit", "C": C, "window": window}
    report(name, preds[name])
for lr in (0.002, 0.02):
    name = f"online_{lr}"
    preds[name] = engine.online_logit(X, mat, lr)
    meta[name] = {"kind": "online_logit", "lr": lr}
    report(name, preds[name])
dropped = []
for i, cfg in enumerate(configs):
    if time.time() - t0 > BUDGET_SECONDS:
        dropped.append(i)
        continue
    params = {k: cfg[k] for k in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples", "colsample_bytree", "reg_lambda")}
    if cfg["window"]:
        params["min_child_samples"] = min(params["min_child_samples"], max(20, cfg["window"] * 80 // 100))
    make = engine.lgb_rank if cfg["objective"] == "rank" else engine.lgb_binary
    name = f"lgb{i:02d}"
    preds[name] = engine.walk_forward(X, mat, make(**params), cols=SETS[cfg["features"]], window=cfg["window"])
    meta[name] = {"kind": "lgb", **cfg}
    report(name, preds[name], f"{cfg['objective']:<6} {cfg['features']:<7} w={cfg['window'] or 'all':<4} trees={cfg['n_estimators']} leaves={cfg['num_leaves']} lr={cfg['learning_rate']}")
if dropped:
    print(f"  time budget reached: configs {dropped} were NOT trained")

np.savez_compressed(r"D:\lootery\work\preds_t1.npz", names=np.array(list(preds)), **preds)
(open(r"D:\lootery\work\preds_t1.json", "w", encoding="utf-8")).write(json.dumps(meta, ensure_ascii=False, indent=1))
z = np.array([kfeat2.auc_z(kfeat2.auc_per_draw(s, mat, dev))[1] for s in preds.values()])
print(f"trained {len(preds)} models; development AUC z-scores: max {z.max():+.2f}, min {z.min():+.2f}, sd {z.std():.2f}; total {time.time() - t0:.0f}s")
