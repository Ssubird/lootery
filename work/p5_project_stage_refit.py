"""P5: 阶段性拟合 applied to the PROJECT's own model.

The project's 命盘线 and 数据线 are weighted sums of a few components: how often each number
came out on past days sharing today's 日干 / 日支 / 时干 / 时支 / 四化星, plus recency and
window frequency.  The project fixes those weights by hand.  Here every weight is freed and
re-fitted by stage (every 30 draws, on the trailing W draws) -- which is what "fit the
current stage" means for this model.  Scores are always for the NEXT stage, except the row
marked hindsight, which is the fit one sees when looking back.
"""
from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

import kfeat
import projfeat

sys.stdout.reconfigure(encoding="utf-8")
rows = projfeat.load_rows()
T = len(rows)
periods = [str(r["period"]) for r in rows]
mat = projfeat.draws_matrix(rows)
F = projfeat.components(mat, rows)

names = list(F)
X = np.stack([F[k] for k in names], axis=2)
d = X.shape[2]
START, STEP = 400, 30
mu, sd = X[100:START].reshape(-1, d).mean(0), X[100:START].reshape(-1, d).std(0) + 1e-9
Z = (X - mu) / sd


def logit(tr: slice) -> LogisticRegression:
    return LogisticRegression(C=0.05, max_iter=200).fit(Z[tr].reshape(-1, d), mat[tr].reshape(-1))


WINDOWS = (30, 60, 120, 300)
S = {f"阶段重拟合 近{W}期": np.full((T, 80), np.nan) for W in WINDOWS}
for extra in ("全历史拟合(逻辑回归)", "全历史拟合(LightGBM)", "跟随近30期最好的单一分量", "跟随近120期最好的单一分量", "事后拟合(阶段内自评,不可实战)"):
    S[extra] = np.full((T, 80), np.nan)
cand = [X[:, :, j] for j in range(d)] + [-X[:, :, j] for j in range(d)]
cum = np.cumsum(np.stack([kfeat.topk_hits(c, mat, np.arange(T), 5, seed=j) for j, c in enumerate(cand)]), axis=1)
coefs = []
for b in range(START, T, STEP):
    e = min(b + STEP, T)
    te = slice(b, e)
    Zp = Z[te].reshape(-1, d)
    for W in WINDOWS:
        m = logit(slice(b - W, b))
        S[f"阶段重拟合 近{W}期"][te] = m.decision_function(Zp).reshape(e - b, 80)
        if W == 30:
            coefs.append(m.coef_[0].copy())
    S["全历史拟合(逻辑回归)"][te] = logit(slice(100, b)).decision_function(Zp).reshape(e - b, 80)
    S["事后拟合(阶段内自评,不可实战)"][te] = logit(te).decision_function(Zp).reshape(e - b, 80)
    g = lgb.LGBMClassifier(n_estimators=80, learning_rate=0.03, num_leaves=7, min_child_samples=200, reg_lambda=10.0, subsample=0.8,
                           subsample_freq=1, n_jobs=8, verbose=-1, random_state=5).fit(X[100:b].reshape(-1, d), mat[100:b].reshape(-1))
    S["全历史拟合(LightGBM)"][te] = g.predict_proba(X[te].reshape(-1, d))[:, 1].reshape(e - b, 80)
    for W in (30, 120):
        S[f"跟随近{W}期最好的单一分量"][te] = cand[int(np.argmax(cum[:, b - 1] - cum[:, b - 1 - W]))][te]

ERAS = (("全部", "2020001", "2099999"), ("2021-22", "2021001", "2022999"), ("2023-24", "2023001", "2024999"), ("2025", "2025001", "2025999"), ("2026", "2026001", "2026999"))
bar = {k: kfeat.breakeven_bar(k)[0] for k in (3, 4, 5)}
print(f"项目模型分量 {d} 个: {names}")
print(f"滚动区间 {periods[START]}..{periods[-1]}，每 {STEP} 期重拟合一次；选5 随机 1.25 / 打平 {bar[5]:.2f}；选3 随机 0.75 / 打平 {bar[3]:.2f}；选4 随机 1.00 / 打平 {bar[4]:.2f}")
print(f"  {'方法':<32}" + "".join(f"{e[0] + ' 选5':>13}{'z':>6}" for e in ERAS) + f"{'全部 选3':>10}{'选4':>8}")
for name, s in S.items():
    line = f"  {name:<32}"
    for _, lo, hi in ERAS:
        idx = np.array([i for i in range(START, T) if lo <= periods[i] <= hi and not np.isnan(s[i]).any()], dtype=int)
        h = kfeat.topk_hits(s, mat, idx, 5)
        line += f"{h.mean():>13.3f}{(h.mean() - 1.25) / (kfeat.null_stats(5)[1] / np.sqrt(len(idx))):>+6.2f}"
    idx = np.arange(START, T)
    print(line + f"{kfeat.topk_hits(s, mat, idx, 3).mean():>10.3f}{kfeat.topk_hits(s, mat, idx, 4).mean():>8.3f}")

coefs = np.array(coefs)
r = [np.corrcoef(coefs[i], coefs[i + 1])[0, 1] for i in range(len(coefs) - 1)]
print(f"\n相邻两个阶段各自拟合出的权重，相关系数平均 {np.mean(r):+.3f}（{len(r)} 对；若阶段规律能延续应明显为正，纯噪声约为 0，标准误 {1 / np.sqrt(len(r) * (d - 2)):.3f}）")
idx = np.arange(START, T)
print("各分量单独使用（全区间 选5 命中 / z）: " + "  ".join(
    f"{n}:{kfeat.topk_hits(X[:, :, j], mat, idx, 5).mean():.3f}({(kfeat.topk_hits(X[:, :, j], mat, idx, 5).mean() - 1.25) / (kfeat.null_stats(5)[1] / np.sqrt(len(idx))):+.1f})"
    for j, n in enumerate(names)))
