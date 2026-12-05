"""P3: do the project's lines ADD anything?  Stack them with the 46 causal features.

Three feature sets, same learners, same walk-forward (refit every 25 draws):
  base      46 causal features (history + exit order)
  project   the project's lines only (mingpan / data / fusion / residual reference ranks)
  both      base + project
Development = before 2026001, sealed = 2026.
"""
from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

import kfeat

sys.stdout.reconfigure(encoding="utf-8")
periods, dates, mat, pos, wd = kfeat.load()
T = len(mat)
X, names = kfeat.build(mat, pos, wd)
z = np.load(r"D:\lootery\work\project_lines.npz")
pp = {str(p): i for i, p in enumerate(z["periods"])}
LINES = ("mingpan_line", "data_line", "fusion_line", "residual_attention_reference")
P = np.full((T + 1, 80, len(LINES)), np.nan, dtype=np.float32)
for j, ln in enumerate(LINES):
    r = kfeat.rank01(z[ln])
    for t, p in enumerate(periods):
        if p in pp:
            P[t, :, j] = r[pp[p]]
ok_rows = ~np.isnan(P[:T]).any(axis=(1, 2))
first = int(np.argmax(ok_rows))
print(f"project lines available for {ok_rows.sum()} of {T} draws (from {periods[first]})")
SETS = {"base": X, "project": P, "both": np.concatenate([X, P], axis=2)}
H0 = periods.index(kfeat.HOLDOUT_FIRST_PERIOD)
LGB = dict(n_estimators=120, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.7, reg_lambda=10.0, n_jobs=8, verbose=-1, random_state=7)
out = {}
for sname, F in SETS.items():
    d = F.shape[2]
    lo0 = max(200, first)
    for mname in ("logit", "lgb"):
        s = np.full((T + 1, 80), np.nan)
        for b in range(kfeat.WF_START, T, 25):
            e = min(b + 25, T)
            tr = np.array([t for t in range(lo0, b) if ok_rows[t]])
            te = np.array([t for t in range(b, e) if ok_rows[t]])
            if len(te) == 0:
                continue
            Xa, ya = F[tr].reshape(-1, d), mat[tr].reshape(-1)
            Xp = F[te].reshape(-1, d)
            if mname == "logit":
                mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
                pred = LogisticRegression(C=0.02, max_iter=300).fit((Xa - mu) / sd, ya).decision_function((Xp - mu) / sd)
            else:
                pred = lgb.LGBMClassifier(**LGB).fit(Xa, ya).predict_proba(Xp)[:, 1]
            s[te] = pred.reshape(len(te), 80)
        out[f"{mname}:{sname}"] = s
    print(f"  {sname} done", flush=True)

bar = {k: kfeat.breakeven_bar(k)[0] for k in (3, 4, 5)}
for label, lo, hi in (("开发期 (2026 以前)", kfeat.WF_START, H0), ("封存期 (2026)", H0, T)):
    print(f"\n== {label} ==   随机 0.75/1.00/1.25，打平 {bar[3]:.3f}/{bar[4]:.3f}/{bar[5]:.3f}")
    print(f"  {'model:features':<18}{'n':>5}" + "".join(f"{'top' + str(k):>9}{'z':>7}" for k in (3, 4, 5, 12)) + f"{'ROI5':>9}")
    for nm, s in out.items():
        idx = np.array([t for t in range(lo, hi) if not np.isnan(s[t]).any()])
        line = f"  {nm:<18}{len(idx):>5}"
        for k in (3, 4, 5, 12):
            h = kfeat.topk_hits(s, mat, idx, k)
            mu, sd = kfeat.null_stats(k)
            line += f"{h.mean():>9.4f}{(h.mean() - mu) / (sd / np.sqrt(len(idx))):>+7.2f}"
        print(line + f"{kfeat.roi(5, kfeat.topk_hits(s, mat, idx, 5)):>+9.1%}")
np.savez_compressed(r"D:\lootery\work\preds_p3.npz", names=np.array(list(out)), **out)
