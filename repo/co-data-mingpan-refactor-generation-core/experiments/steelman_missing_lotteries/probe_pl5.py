"""Steel-man probe(参数化位数版): 把快乐8主架构那种"带特征工程的 ML 预测"
严格搬到排列五(5 位逐位 10 类多分类)。

这是 steelman_3d_probe/predict_3d.py 的位数泛化版 —— 协议逐字一致(同款 HGBC、
同款防泄漏特征、同款扩展窗 walk-forward、同款置换检验),只把 N_POSITIONS 从 3
提到 5,用来补齐"排列五号码层到底有没有可被 ML 提取的预测力"这一空白。

铁律(全局 No-Silent-Fallback): 绝不伪造、绝不 mock、绝不静默 fallback、
失败直接抛错暴露。所有数字真跑。AUC≈0.50 且置换 p≈0.5 → 号码层零信号,如实写出。

数学先验(诚实声明): 排列五逐位独立均匀 U{0..9},任何只依赖历史的特征对下一位
都是独立的 → 贝叶斯最优分类器输出均匀分布,OOS macro-AUC 的总体真值 = 0.50。
本脚本是对这一数学事实的实测确认,不是去"找信号"。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss

# ---- 常量(无 magic number) ----
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PL5_PATH = os.path.join(ROOT, "data", "raw", "multi_lottery", "pl5_history.json")
RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pl5_results.json")

N_DIGITS = 10                      # 每位 0-9
N_POSITIONS = 5                    # 排列五 5 位
LAG_K = 5
ROLL_WINDOWS = (30, 60, 120, 240)
N_TEST = 1000                      # 测试窗(最后 N_TEST 期)
RETRAIN_EVERY = 50
N_PERMUTATIONS = 30
RANDOM_SEED = 12345
PERM_N_JOBS = 8

HGBC_MAX_ITER = 120
HGBC_MAX_DEPTH = 4

STAKE = 2.0
PL5_PRIZE = 100000.0               # 排列五直选单注赔率(固定 10 万)
UNIFORM_LOGLOSS = math.log(N_DIGITS)


def load_chronological(path: str, n_positions: int) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: 期望非空 list")
    rows = list(reversed(raw))  # 磁盘降序 → 升序
    periods = [r["period"] for r in rows]
    if not (periods[0] < periods[-1]):
        raise ValueError(f"{path}: 反转后 first({periods[0]}) 应 < last({periods[-1]})")
    mains = np.array([r["main"] for r in rows], dtype=int)
    if mains.shape[1] != n_positions:
        raise ValueError(f"{path}: main 维度应为 {n_positions}, got {mains.shape}")
    if mains.min() < 0 or mains.max() > N_DIGITS - 1:
        raise ValueError(f"{path}: 数字越界 [{mains.min()},{mains.max()}]")
    data = {"period": periods}
    for pos in range(n_positions):
        data[f"d{pos}"] = mains[:, pos]
    return pd.DataFrame(data)


def build_features(df: pd.DataFrame, n_positions: int) -> pd.DataFrame:
    """为每期 t 构造仅依赖 index<t 历史的特征(逐字复刻 predict_3d 的防泄漏逻辑)。"""
    n = len(df)
    digits = df[[f"d{p}" for p in range(n_positions)]].to_numpy()
    feats: dict[str, np.ndarray] = {}

    # 1) 近 K 期各位滞后数字
    for lag in range(1, LAG_K + 1):
        for pos in range(n_positions):
            col = np.full(n, np.nan)
            col[lag:] = digits[:-lag, pos]
            feats[f"lag{lag}_p{pos}"] = col

    # 2) 滚动频率(基于 shift(1) 序列, 仅用 index<t)
    for pos in range(n_positions):
        seq = digits[:, pos]
        past = np.roll(seq, 1).astype(float)
        past[0] = np.nan
        for d in range(N_DIGITS):
            ind = (past == d).astype(float)
            ind[np.isnan(past)] = 0.0
            csum = np.cumsum(ind)
            for w in ROLL_WINDOWS:
                roll = csum.copy()
                roll[w:] = csum[w:] - csum[:-w]
                roll[np.arange(n) < w] = np.nan
                feats[f"freq_p{pos}_d{d}_w{w}"] = roll

    # 3) 距上次出现 gap(更新 last_seen 前先填本行, 不泄漏)
    for pos in range(n_positions):
        seq = digits[:, pos]
        last_seen = np.full(N_DIGITS, -1, dtype=int)
        gap_cols = {d: np.full(n, np.nan) for d in range(N_DIGITS)}
        for t in range(n):
            for d in range(N_DIGITS):
                if last_seen[d] >= 0:
                    gap_cols[d][t] = t - last_seen[d]
            last_seen[seq[t]] = t
        for d in range(N_DIGITS):
            feats[f"gap_p{pos}_d{d}"] = gap_cols[d]

    # 4) 上一期该位 one-hot(转移特征)
    for pos in range(n_positions):
        prev = np.roll(digits[:, pos], 1).astype(float)
        prev[0] = np.nan
        for d in range(N_DIGITS):
            oh = (prev == d).astype(float)
            oh[np.isnan(prev)] = np.nan
            feats[f"prev_onehot_p{pos}_d{d}"] = oh

    # 5) 上一期总和 / 奇偶(整体结构, 仍只用过去)
    prev_sum = np.roll(digits.sum(axis=1), 1).astype(float)
    prev_sum[0] = np.nan
    feats["prev_sum"] = prev_sum
    feats["prev_sum_odd"] = np.where(np.isnan(prev_sum), np.nan, (prev_sum % 2))

    return pd.DataFrame(feats, index=df.index)


@dataclass
class FoldProba:
    test_idx: np.ndarray
    proba: dict[int, np.ndarray]
    y_true: dict[int, np.ndarray]


def _make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=HGBC_MAX_ITER, learning_rate=0.08, max_depth=HGBC_MAX_DEPTH,
        l2_regularization=1.0, early_stopping=False, random_state=RANDOM_SEED,
    )


def _align_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    full = np.zeros((proba.shape[0], N_DIGITS))
    for j, c in enumerate(classes):
        full[:, int(c)] = proba[:, j]
    s = full.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return full / s


def walk_forward(df: pd.DataFrame, fdf: pd.DataFrame, n_positions: int,
                 shuffle_labels: bool = False,
                 rng: np.random.Generator | None = None) -> FoldProba:
    n = len(df)
    if n < N_TEST + RETRAIN_EVERY * 5:
        raise ValueError(f"样本不足: n={n}")
    test_start = n - N_TEST
    X_all = fdf.to_numpy(dtype=float)
    y_all = {pos: df[f"d{pos}"].to_numpy(dtype=int) for pos in range(n_positions)}
    warmup = max(ROLL_WINDOWS) + LAG_K + 1

    proba = {pos: np.zeros((N_TEST, N_DIGITS)) for pos in range(n_positions)}
    y_true = {pos: np.zeros(N_TEST, dtype=int) for pos in range(n_positions)}
    test_idx = np.arange(test_start, n)

    for block_start in range(test_start, n, RETRAIN_EVERY):
        block_end = min(block_start + RETRAIN_EVERY, n)
        tr_mask = (np.arange(n) < block_start) & (np.arange(n) >= warmup)
        valid_tr = tr_mask & ~np.isnan(X_all).any(axis=1)
        X_tr = X_all[valid_tr]
        te_rows = np.arange(block_start, block_end)
        X_te = X_all[te_rows]
        if np.isnan(X_te).any():
            med = np.nanmedian(X_tr, axis=0)
            X_te = np.where(np.isnan(X_te), med, X_te)
        for pos in range(n_positions):
            y_tr = y_all[pos][valid_tr].copy()
            if shuffle_labels:
                assert rng is not None
                rng.shuffle(y_tr)
            clf = _make_model()
            clf.fit(X_tr, y_tr)
            p = _align_proba(clf.predict_proba(X_te), clf.classes_)
            rel = te_rows - test_start
            proba[pos][rel] = p
            y_true[pos][rel] = y_all[pos][te_rows]

    return FoldProba(test_idx=test_idx, proba=proba, y_true=y_true)


def positional_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    top1 = (p.argmax(1) == y).mean() * 100.0
    top3_pred = np.argsort(-p, axis=1)[:, :3]
    top3 = np.mean([y[i] in top3_pred[i] for i in range(len(y))]) * 100.0
    auc = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(N_DIGITS)))
    ll = log_loss(y, p, labels=list(range(N_DIGITS)))
    return {
        "oos_top1_acc_pct": round(float(top1), 4),
        "oos_top3_acc_pct": round(float(top3), 4),
        "oos_macro_auc": round(float(auc), 6),
        "logloss": round(float(ll), 6),
        "uniform_logloss": round(float(UNIFORM_LOGLOSS), 6),
    }


def pooled_macro_auc(fp: FoldProba, n_positions: int) -> float:
    aucs = [roc_auc_score(fp.y_true[pos], fp.proba[pos], multi_class="ovr",
                          average="macro", labels=list(range(N_DIGITS)))
            for pos in range(n_positions)]
    return float(np.mean(aucs))


def permutation_test(df: pd.DataFrame, fdf: pd.DataFrame, n_positions: int, real_auc: float) -> dict:
    from joblib import Parallel, delayed, parallel_backend
    from threadpoolctl import threadpool_limits

    def one_perm(k: int) -> float:
        with threadpool_limits(limits=1):
            fp = walk_forward(df, fdf, n_positions, shuffle_labels=True,
                              rng=np.random.default_rng(RANDOM_SEED + 1000 + k))
            return pooled_macro_auc(fp, n_positions)

    with parallel_backend("loky", inner_max_num_threads=1):
        perm = np.array(Parallel(n_jobs=PERM_N_JOBS)(
            delayed(one_perm)(k) for k in range(N_PERMUTATIONS)))
    return {
        "n_permutations": N_PERMUTATIONS,
        "permutation_auc_mean": round(float(perm.mean()), 6),
        "permutation_auc_std": round(float(perm.std()), 6),
        "permutation_auc_max": round(float(perm.max()), 6),
        "real_auc": round(float(real_auc), 6),
        "permutation_p": round(float((perm >= real_auc).mean()), 6),
    }


def run_dataset(path: str, label: str, n_positions: int) -> dict:
    df = load_chronological(path, n_positions)
    fdf = build_features(df, n_positions)
    fp = walk_forward(df, fdf, n_positions, shuffle_labels=False)
    per_position = []
    for pos in range(n_positions):
        m = positional_metrics(fp.proba[pos], fp.y_true[pos])
        m["position"] = pos + 1
        per_position.append(m)
    pooled = pooled_macro_auc(fp, n_positions)
    return {
        "label": label,
        "n_rows": int(len(df)),
        "n_test": int(len(fp.test_idx)),
        "n_positions": n_positions,
        "model_used": "HistGradientBoostingClassifier",
        "per_position": per_position,
        "pooled_macro_auc": round(float(pooled), 6),
        "theoretical_random_roi_pct": round((PL5_PRIZE / N_DIGITS ** n_positions / STAKE - 1) * 100.0, 4),
        "permutation": permutation_test(df, fdf, n_positions, pooled),
    }


def main():
    print(f"[steel-man pl5 probe] 排列五 {N_POSITIONS} 位逐位 10 类多分类")
    print(f"[random baselines] top1=10%, top3=30%, macro-AUC=0.50")
    print(f"[theoretical EV] 直选 = {PL5_PRIZE}/(10^{N_POSITIONS})/{STAKE} - 1 = -50%")
    print("=" * 70)
    out = run_dataset(PL5_PATH, "pl5", N_POSITIONS)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"pl5": out}, f, ensure_ascii=False, indent=2)
    print(f"\n[results saved] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
