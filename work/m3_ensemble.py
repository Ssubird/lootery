"""M3: stage-adaptive ensemble, then ONE test on draws no decision was allowed to see.

Timeline
  development  : walk-forward predictions for draws before 2026001 (models, features and
                 ensemble rules were chosen here and nowhere else)
  sealed test  : every draw from 2026001 on -- scored once, by this script

Ensembles (all strictly causal: weights for draw t use results of draws < t only)
  blend_mean          equal-weight rank average of all models
  follow_best_W       play whichever model did best over the last W draws   (阶段性切换)
  hedge_eta           exponential weights on recent top-5 results            (online learning)
  meta_lgb            LightGBM stacked on the base models' ranks, refit every 25 draws
"""
from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np

import kfeat

sys.stdout.reconfigure(encoding="utf-8")
periods, dates, mat, pos, wd = kfeat.load()
T = len(mat)
H0 = periods.index(kfeat.HOLDOUT_FIRST_PERIOD)
P = {}
for f in ("preds_m1.npz", "preds_m2.npz"):
    z = np.load(rf"D:\lootery\work\{f}")
    for n in z["names"]:
        P[str(n)] = z[str(n)]
if P["lgb_exp"].shape[0] != T + 1:
    raise SystemExit("predictions and data are out of sync: re-run m1/m2")
names = list(P)
R = {n: kfeat.rank01(P[n]) for n in names}
start = max(int(np.argmax(~np.isnan(R[n]).any(1))) for n in names)
dev = np.arange(start, H0)
test = np.arange(H0, T)
print(f"models {len(names)}; development draws {len(dev)} ({periods[start]}..{periods[H0 - 1]}); sealed test draws {len(test)} ({periods[H0]}..{periods[-1]})")
BAR = {k: kfeat.breakeven_bar(k)[0] for k in (3, 4, 5)}

stack = np.stack([R[n] for n in names], axis=0)                       # (M, T+1, 80)
ens: dict[str, np.ndarray] = {"blend_mean": stack.mean(0)}
h5 = np.full((len(names), T), np.nan)
ok = np.arange(start, T)
for i, n in enumerate(names):
    h5[i, ok] = kfeat.topk_hits(R[n], mat, ok, 5)
c5 = np.nancumsum(np.where(np.isnan(h5), 0, h5), axis=1)
for W in (10, 30, 60, 120):
    s = np.full((T + 1, 80), np.nan)
    for t in range(start + W, T + 1):
        trail = c5[:, t - 1] - c5[:, t - 1 - W]
        s[t] = stack[int(np.argmax(trail)), t]
    ens[f"follow_best_{W}"] = s
for eta in (0.05, 0.3):
    s = np.full((T + 1, 80), np.nan)
    logw = np.zeros(len(names))
    for t in range(start, T + 1):
        w = np.exp(logw - logw.max())
        s[t] = np.tensordot(w / w.sum(), stack[:, t], axes=1)
        if t < T:
            logw = 0.98 * logw + eta * (h5[:, t] - 1.25)
    ens[f"hedge_{eta}"] = s
feat = np.transpose(stack, (1, 2, 0))                                 # (T+1, 80, M)
s = np.full((T + 1, 80), np.nan)
for b in range(start + 300, T + 1, 25):
    e = min(b + 25, T + 1)
    m = lgb.LGBMClassifier(n_estimators=60, learning_rate=0.03, num_leaves=7, min_child_samples=400, reg_lambda=20.0,
                           subsample=0.8, subsample_freq=1, n_jobs=14, verbose=-1, random_state=3)
    m.fit(feat[start:b].reshape(-1, len(names)), mat[start:b].reshape(-1))
    s[b:e] = m.predict_proba(feat[b:e].reshape(-1, len(names)))[:, 1].reshape(e - b, 80)
ens["meta_lgb"] = s

ALL = {**R, **ens}


def table(title: str, idx_all: np.ndarray):
    print()
    print("=" * 118)
    print(title)
    print("=" * 118)
    print(f"  {'model':<22}{'n':>5}{'top3':>8}{'z':>7}{'top4':>8}{'z':>7}{'top5':>8}{'z':>7}{'top10':>8}{'z':>7}{'top20':>8}{'z':>7}{'ROI3':>8}{'ROI4':>8}{'ROI5':>8}")
    out = {}
    for n, sc_ in ALL.items():
        idx = idx_all[~np.isnan(sc_[idx_all]).any(1)]
        r = kfeat.summarize(n, sc_, mat, idx)
        out[n] = r
        print(f"  {n:<22}{r['n']:>5}" + "".join(f"{r[f'hit{k}']:>8.4f}{r[f'z{k}']:>+7.2f}" for k in (3, 4, 5, 10, 20))
              + "".join(f"{r[f'roi{k}']:>+8.1%}" for k in (3, 4, 5)))
    print(f"  {'-- fair-draw value':<22}{'':>5}{0.75:>8.4f}{'':>7}{1.0:>8.4f}{'':>7}{1.25:>8.4f}{'':>7}{2.5:>8.4f}{'':>7}{5.0:>8.4f}")
    print(f"  {'-- break-even needs':<22}{'':>5}{BAR[3]:>8.4f}{'':>7}{BAR[4]:>8.4f}{'':>7}{BAR[5]:>8.4f}")
    return out


devr = table("DEVELOPMENT (walk-forward, draws before 2026001)", dev)

# ---- pre-registered choice, made on development data only
champion = max(devr, key=lambda n: devr[n]["z5"])
print(f"\n  pre-registered for the sealed test: champion = '{champion}' (best development top-5, z {devr[champion]['z5']:+.2f} out of {len(devr)} candidates)")
zs = np.array([devr[n][f"z{k}"] for n in devr for k in (3, 4, 5)])
print(f"  development z-scores across {len(zs)} model x play cells: max {zs.max():+.2f}, min {zs.min():+.2f}, sd {zs.std():.2f} (pure chance gives sd ~1, max ~ +2.5)")

testr = table("SEALED TEST (2026001 onwards -- never used for any choice)", test)

print()
print("=" * 118)
print("VERDICT on the sealed test")
print("=" * 118)
for n in (champion, "blend_mean"):
    r = testr[n]
    idx = test[~np.isnan(ALL[n][test]).any(1)]
    for k in (3, 4, 5):
        h = kfeat.topk_hits(ALL[n], mat, idx, k)
        mu, sd = kfeat.null_stats(k)
        se = sd / np.sqrt(len(idx))
        print(f"  {n:<16} 选{k}: mean hits {h.mean():.4f}  (fair {mu:.2f}, z {(h.mean() - mu) / se:+.2f});  break-even needs {BAR[k]:.4f} -> short by {(BAR[k] - h.mean()) / se:.1f} standard errors;  realised ROI {kfeat.roi(k, h):+.1%}")
r = np.corrcoef([devr[n]["z5"] for n in ALL], [testr[n]["z5"] for n in ALL])[0, 1]
print(f"\n  do models that looked better in development stay better in the test?  correlation of top-5 z across {len(ALL)} models: {r:+.2f}")
best_dev = sorted(devr, key=lambda n: -devr[n]["z5"])[:5]
print("  top-5 development models -> their sealed-test top-5 z: " + ",  ".join(f"{n} {devr[n]['z5']:+.2f} -> {testr[n]['z5']:+.2f}" for n in best_dev))

# ---- by quarter of the sealed test: is there ANY stage in which the champion works?
print(f"\n  champion '{champion}' by stage of the sealed test (top-5 hits, fair 1.25):")
idx = test[~np.isnan(ALL[champion][test]).any(1)]
h = kfeat.topk_hits(ALL[champion], mat, idx, 5)
for a in range(0, len(idx), 30):
    seg = h[a:a + 30]
    if len(seg) >= 20:
        print(f"    {periods[idx[a]]}..{periods[idx[min(a + 29, len(idx) - 1)]]}: {seg.mean():.3f}  ({'above' if seg.mean() > 1.25 else 'below'} fair)")
above = np.array([h[a:a + 30].mean() > 1.25 for a in range(0, len(idx) - 19, 30)])
print(f"    stages above fair: {above.sum()} of {len(above)} (a coin gives about half)")

# ---- next draw (for the record; the test above says how much weight it deserves)
nxt = ALL[champion][T]
if not np.isnan(nxt).any():
    order = np.argsort(-nxt)[:10] + 1
    print(f"\n  for the record, '{champion}' top-10 for the draw after {periods[-1]}: {' '.join(f'{v:02d}' for v in order)}")
    print("  (the sealed test above is the measure of what these are worth)")
