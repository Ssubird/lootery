"""Steel-man probe: 把快乐8主架构那种"带特征工程的 ML 预测"严格搬到
集合型彩种(双色球红区 / 大乐透前区)的逐号二分类预测。

这是用户"研究大奖模型"的诚实回答 —— 不是给一个假装能预测的模型,而是用与
steelman_3d_probe / Stage74 完全同一套统计框架, 严格 walk-forward 实测:
**集合型大奖彩种的号码层到底有没有可被 ML 提取的预测力?**

结构对照(关键)：
  - 3D 是"逐位 10 类多分类"。集合型(ssq/dlt)是"每个号下期是否出现"的二分类,
    与快乐8 主架构 per-number 结构一致 —— 这才是公平的 steel-man。
  - 标签: y[t, num] = 1 if num ∈ draw[t] else 0。
  - 特征严格只用 index<t 历史: 各号近 K 期出现 one-hot、滚动频率(多窗)、
    距上次出现 gap、上期共现计数。无任何未来泄漏。
  - 模型: HistGradientBoostingClassifier(与快乐8 GBM 同族)。
  - 指标: 逐号 OOS ROC-AUC(pooled)、top-k 命中率 vs 超几何期望、
    池策略"中 ≥4 个"频率 vs 随机。
  - 置换检验: 打乱训练标签重训 ≥30 次, 报置换 AUC 与真实 AUC 的 p 值。

铁律(全局 No-Silent-Fallback): 绝不伪造、绝不 mock、绝不静默 fallback、
失败直接抛错暴露。所有数字真跑。若 AUC≈0.50 且置换 p≈0.5 → 号码层零信号,
诚实写出"不可预测", 不得包装成"有效"。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Callable

import numpy as np

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# ---- 常量(无 magic number) ----
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data", "raw", "multi_lottery")
RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")

LAG_K = 5                          # 近 5 期出现 one-hot
ROLL_WINDOWS = (10, 30, 60, 120)   # 滚动出现频率窗口
N_TEST = 600                       # 测试窗(最后 N_TEST 期)
RETRAIN_EVERY = 50                 # 每 50 期重训
N_PERMUTATIONS = 30                # 置换次数
RANDOM_SEED = 12345
PERM_N_JOBS = 8

HGBC_MAX_ITER = 150
HGBC_MAX_DEPTH = 4

STAKE = 2.0

# 每个彩种: (universe_low, universe_high, pick) —— 主区/前区
# 7lc 只测 7 个基本号(30选7); special(从剩余23开1)不进号码层可预测性检验。
# sh15x5 是 15选5,抽样密度 33% 但 universe 极小,接近确定性,是 steel-man 里最该有信号的一个。
ZONES = {
    "ssq": {"low": 1, "high": 33, "pick": 6, "name": "双色球红区"},
    "dlt": {"low": 1, "high": 35, "pick": 5, "name": "大乐透前区"},
    "7lc": {"low": 1, "high": 30, "pick": 7, "name": "七乐彩基本号"},
    "sh15x5": {"low": 1, "high": 15, "pick": 5, "name": "上海15选5"},
}


def hypergeom_expected_hits(universe: int, pick: int, chosen: int) -> float:
    """选 chosen 个号、开奖 pick 个、universe 总数 → 期望命中 = chosen*pick/universe。"""
    return chosen * pick / universe


# ============================================================
# 数据加载(升序校验, 无 fallback)
# ============================================================
def load_chronological(key: str) -> list[list[int]]:
    path = os.path.join(DATA_DIR, f"{key}_history.json")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: 期望非空 list")
    rows = list(reversed(raw))  # 磁盘降序 → 升序
    periods = [r["period"] for r in rows]
    if not (periods[0] < periods[-1]):
        raise ValueError(f"{path}: 反转后 first({periods[0]}) 应 < last({periods[-1]})")
    draws = [[int(n) for n in r["main"]] for r in rows]
    z = ZONES[key]
    for d in draws:
        if len(d) != z["pick"]:
            raise ValueError(f"{key}: 主区应 {z['pick']} 号, got {len(d)}: {d}")
        if min(d) < z["low"] or max(d) > z["high"]:
            raise ValueError(f"{key}: 号码越界 {d}")
    return draws


# ============================================================
# 标签 + 特征(严格 index<t)
# ============================================================
def build_labels(draws: list[list[int]], low: int, high: int) -> np.ndarray:
    """y[t, num_idx] = 1 if (low+num_idx) ∈ draws[t]."""
    n = len(draws)
    size = high - low + 1
    y = np.zeros((n, size), dtype=int)
    for t, d in enumerate(draws):
        for num in d:
            y[t, num - low] = 1
    return y


def build_features(y: np.ndarray) -> np.ndarray:
    """为每个 (期 t, 号 num) 构造仅依赖 index<t 历史的特征。

    返回 X[t, num] 的特征矩阵, 形状 (n, size, n_feat)。第 t 行只用 t-1..0 的开奖。
    """
    n, size = y.shape
    feats: list[np.ndarray] = []

    # 1) 近 K 期是否出现(one-hot lag)
    for lag in range(1, LAG_K + 1):
        col = np.zeros((n, size))
        col[lag:] = y[:-lag]
        feats.append(col)

    # 2) 滚动出现频率(多窗口, 仅 index<t → 基于 shift(1))
    past = np.zeros((n, size))
    past[1:] = y[:-1]  # past[t] = y[t-1]
    csum = np.cumsum(past, axis=0)
    for w in ROLL_WINDOWS:
        roll = csum.copy()
        roll[w:] = csum[w:] - csum[:-w]
        avail = np.arange(n).reshape(-1, 1)
        roll = np.where(avail < w, np.nan, roll)
        feats.append(roll / float(w))  # 归一成频率

    # 3) 距上次出现 gap(自上次该号出现以来的间隔; 仅看过去)
    gap = np.full((n, size), np.nan)
    last_seen = np.full(size, -1, dtype=int)
    for t in range(n):
        for num in range(size):
            if last_seen[num] >= 0:
                gap[t, num] = t - last_seen[num]
        for num in range(size):  # 更新放在填完本行之后, 不泄漏
            if y[t, num]:
                last_seen[num] = t
    feats.append(gap)

    # 4) 上一期总体: 该号上期是否出现 + 上期开奖密度(占位特征, 仍只用过去)
    prev = np.zeros((n, size))
    prev[1:] = y[:-1]
    feats.append(prev)

    X = np.stack(feats, axis=-1)  # (n, size, n_feat)
    return X


# ============================================================
# Walk-forward(扩展窗, per-number 二分类, 所有号共享一个模型)
# ============================================================
@dataclass
class FoldResult:
    proba: np.ndarray   # (n_test, size) 每号下期出现概率
    y_true: np.ndarray  # (n_test, size)


def _make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=HGBC_MAX_ITER, learning_rate=0.08, max_depth=HGBC_MAX_DEPTH,
        l2_regularization=1.0, early_stopping=False, random_state=RANDOM_SEED,
    )


def walk_forward(X: np.ndarray, y: np.ndarray,
                 shuffle_labels: bool = False,
                 rng: np.random.Generator | None = None) -> FoldResult:
    """扩展窗 walk-forward。把 (期,号) 摊平成样本: 一个模型学"任意号下期是否出现"。

    训练样本 = 所有 index<block_start 且特征完整的 (t,num) 对; 测试 = 当前块。
    shuffle_labels=True 仅打乱训练标签(置换检验)。
    """
    n, size, n_feat = X.shape
    warmup = max(ROLL_WINDOWS) + LAG_K + 1
    if n < N_TEST + warmup + RETRAIN_EVERY:
        raise ValueError(f"样本不足: n={n}")
    test_start = n - N_TEST
    proba = np.zeros((N_TEST, size))
    y_true = np.zeros((N_TEST, size), dtype=int)

    for block_start in range(test_start, n, RETRAIN_EVERY):
        block_end = min(block_start + RETRAIN_EVERY, n)
        tr_rows = np.arange(warmup, block_start)
        Xtr = X[tr_rows].reshape(-1, n_feat)
        ytr = y[tr_rows].reshape(-1).copy()
        valid = ~np.isnan(Xtr).any(axis=1)
        Xtr, ytr = Xtr[valid], ytr[valid]
        if shuffle_labels:
            assert rng is not None
            rng.shuffle(ytr)
        clf = _make_model()
        clf.fit(Xtr, ytr)
        te_rows = np.arange(block_start, block_end)
        Xte = X[te_rows].reshape(-1, n_feat)
        med = np.nanmedian(Xtr, axis=0)
        Xte = np.where(np.isnan(Xte), med, Xte)
        p = clf.predict_proba(Xte)[:, 1].reshape(len(te_rows), size)
        rel = te_rows - test_start
        proba[rel] = p
        y_true[rel] = y[te_rows]

    return FoldResult(proba=proba, y_true=y_true)


# ============================================================
# 指标
# ============================================================
def pooled_auc(fr: FoldResult) -> float:
    return float(roc_auc_score(fr.y_true.reshape(-1), fr.proba.reshape(-1)))


def topk_hit_stats(fr: FoldResult, pick: int, universe: int) -> dict:
    """每期取模型 top-pick 个号当一注, 统计平均命中 vs 超几何期望。"""
    n_test = fr.proba.shape[0]
    hits = []
    ge4 = 0
    for i in range(n_test):
        top = np.argsort(-fr.proba[i])[:pick]
        h = int(fr.y_true[i, top].sum())
        hits.append(h)
        if h >= 4:
            ge4 += 1
    exp = hypergeom_expected_hits(universe, pick, pick)
    return {
        "pick": pick,
        "mean_hits": round(float(np.mean(hits)), 4),
        "hypergeom_expected_hits": round(exp, 4),
        "hit_ge4_periods": ge4,
        "hit_ge4_rate": round(ge4 / n_test, 4),
    }


def permutation_test(X: np.ndarray, y: np.ndarray, real_auc: float) -> dict:
    from joblib import Parallel, delayed, parallel_backend
    from threadpoolctl import threadpool_limits

    def one_perm(k: int) -> float:
        with threadpool_limits(limits=1):
            fr = walk_forward(X, y, shuffle_labels=True,
                              rng=np.random.default_rng(RANDOM_SEED + 1000 + k))
            return pooled_auc(fr)

    with parallel_backend("loky", inner_max_num_threads=1):
        perm = np.array(Parallel(n_jobs=PERM_N_JOBS)(
            delayed(one_perm)(k) for k in range(N_PERMUTATIONS)))
    return {
        "n_permutations": N_PERMUTATIONS,
        "permutation_auc_mean": round(float(perm.mean()), 6),
        "permutation_auc_max": round(float(perm.max()), 6),
        "real_auc": round(float(real_auc), 6),
        "permutation_p": round(float((perm >= real_auc).mean()), 6),
    }


def run_dataset(key: str) -> dict:
    z = ZONES[key]
    draws = load_chronological(key)
    y = build_labels(draws, z["low"], z["high"])
    X = build_features(y)
    fr = walk_forward(X, y)
    auc = pooled_auc(fr)
    out = {
        "lottery": key,
        "zone_name": z["name"],
        "universe": z["high"] - z["low"] + 1,
        "pick": z["pick"],
        "n_rows": len(draws),
        "n_test": int(fr.proba.shape[0]),
        "model_used": "HistGradientBoostingClassifier",
        "pooled_oos_auc": round(auc, 6),
        "topk": topk_hit_stats(fr, z["pick"], z["high"] - z["low"] + 1),
        "permutation": permutation_test(X, y, auc),
    }
    return out


def main():
    print("[steel-man set-lottery probe] ssq 红区 / dlt 前区 / 7lc 基本号 / sh15x5 per-number 二分类")
    print("=" * 70)
    results = {}
    for key in ("ssq", "dlt", "7lc", "sh15x5"):
        print(f"\n>>> {ZONES[key]['name']}")
        out = run_dataset(key)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        results[key] = out
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[results saved] {RESULTS_PATH}")


if __name__ == "__main__":
    main()
