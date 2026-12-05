"""借鉴快乐8主线的 per-number 排序器, 实测集合型彩种(ssq红/dlt前区/7lc)的样本外可排序性.
忠实复刻快乐8 edge 的特征族: cadence(滚动频率) + gap + 共现矩阵. 严格无泄漏(只用 t 之前的开奖).
诚实: 报真实数字, 失败抛错, 不伪造.
"""
from __future__ import annotations
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

GAMES = {  # key -> (path, N, K=draw size, field)
    "ssq_red": ("data/raw/multi_lottery/ssq_history.json", 33, 6, "main"),
    "dlt_front": ("data/raw/multi_lottery/dlt_history.json", 35, 5, "main"),
    "7lc": ("data/raw/multi_lottery/7lc_history.json", 30, 7, "main"),
}
WINDOWS = (30, 60, 120)
MIN_HIST = 130
TEST_PERIODS = 400
RETRAIN_EVERY = 40
N_PERM = 15


def load_chrono(path, field):
    rows = json.load(open(path, encoding="utf-8"))
    rows = sorted(rows, key=lambda r: int(str(r["period"])))  # 升序
    return [tuple(int(x) for x in r[field]) for r in rows]


def build_features(draws, N):
    """在线扫一遍, 严格只用 t 之前的开奖构造特征. 返回 X(rows), y, period_idx."""
    T = len(draws)
    last_seen = {n: -1 for n in range(1, N + 1)}
    C = np.zeros((N + 1, N + 1), dtype=np.float64)  # 共现计数
    win = {w: {n: 0 for n in range(1, N + 1)} for w in WINDOWS}
    X, y, pidx = [], [], []
    for t in range(T):
        if t >= MIN_HIST:
            prev = draws[t - 1]
            cur = set(draws[t])
            for n in range(1, N + 1):
                feat = [win[w][n] / w for w in WINDOWS]
                feat.append(min(t - 1 - last_seen[n], 500) if last_seen[n] >= 0 else 500)
                feat.append(1.0 if n in prev else 0.0)
                feat.append(float(sum(C[n][m] for m in prev)))
                X.append(feat); y.append(1 if n in cur else 0); pidx.append(t)
        # 用 draws[t] 更新结构(在算完特征之后, 防泄漏)
        d = draws[t]
        for a in d:
            for b in d:
                C[a][b] += 1
            last_seen[a] = t
            for w in WINDOWS: win[w][a] += 1
        for w in WINDOWS:
            if t - w >= 0:
                for a in draws[t - w]: win[w][a] -= 1
    return np.array(X), np.array(y), np.array(pidx)


def evaluate(draws, N, K, shuffle=False, rng=None):
    X, y, pidx = build_features(draws, N)
    T = len(draws)
    test_start = T - TEST_PERIODS
    train_mask = pidx < test_start
    Xtr_all, ytr_all = X[train_mask], y[train_mask]
    if shuffle:
        ytr_all = rng.permutation(ytr_all)
    probs = np.full(len(y), np.nan)
    model = None
    for blk, ts in enumerate(range(test_start, T)):
        if blk % RETRAIN_EVERY == 0:
            m = pidx < ts
            ytr = rng.permutation(y[m]) if shuffle else y[m]
            model = LogisticRegression(max_iter=200, C=1.0)
            model.fit(X[m], ytr)
        sel = pidx == ts
        if sel.any():
            probs[sel] = model.predict_proba(X[sel])[:, 1]
    test_mask = (pidx >= test_start) & ~np.isnan(probs)
    auc = roc_auc_score(y[test_mask], probs[test_mask])
    # top-K 叠中提升
    overlaps = []
    for ts in range(test_start, T):
        sel = pidx == ts
        if not sel.any(): continue
        order = np.argsort(-probs[sel])
        topk = set(np.where(sel)[0][order[:K]])
        actual = set(np.where(sel & (y == 1))[0])
        overlaps.append(len(topk & actual))
    return auc, float(np.mean(overlaps)), K * K / N


def main():
    out = {}
    for key, (path, N, K, field) in GAMES.items():
        draws = load_chrono(path, field)
        rng = np.random.default_rng(7)
        auc, mean_ov, base_ov = evaluate(draws, N, K, shuffle=False, rng=rng)
        perms = []
        for k in range(N_PERM):
            r = np.random.default_rng(1000 + k)
            pa, _, _ = evaluate(draws, N, K, shuffle=True, rng=r)
            perms.append(pa)
        perms = np.array(perms)
        out[key] = {
            "N": N, "K": K, "n_periods": len(draws), "test_periods": TEST_PERIODS,
            "per_number_oos_auc": round(float(auc), 5),
            "perm_auc_mean": round(float(perms.mean()), 5),
            "perm_auc_max": round(float(perms.max()), 5),
            "perm_p_value": round(float((perms >= auc).mean()), 4),
            "topK_overlap_model": round(mean_ov, 4),
            "topK_overlap_random": round(base_ov, 4),
            "overlap_lift_pct": round((mean_ov / base_ov - 1) * 100, 2),
        }
        print(key, json.dumps(out[key], ensure_ascii=False))
    print("\n=== ALL ===")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
