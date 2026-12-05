"""pl3 深挖: 决定 pos3 AUC≈0.533 旗标是真信号还是多重比较 / 置换分辨率假象。

复用 predict_3d 的同款防泄漏特征与扩展窗 walk-forward(DRY), 只在其上叠加:
  1) 逐位真实 macro-AUC(确认 pos3≈0.533, pos1/pos2≈0.50)。
  2) split-half 稳定性: 同一批 shuffle 同时记录 full / 前500 / 后500 三视图 AUC
     —— 真机器 bias 在两半都在, 假阳性会集中在某一半。零额外置换成本。
  3) 逐位置换检验 N=150(原仅 30): 给经验 p(下限 1/150) + 参数化 z 推断 p
     —— 经验 p 受分辨率下限封顶, 参数化 z 用置换零分布的 mean/std 做高斯外推。
  4) 多重比较框架: pl3 内 3 位 / 全盘 ~15 位 / best-of-K max 统计量 FWER。

铁律(No-Silent-Fallback): 不伪造、不 mock、不静默 fallback; 失败直接抛错。
已知事实: 直选 ROI 恒 -35%~-48%(超几何抽水), 即便统计旗标为真也不可盈利。
本脚本只回答"号码层是否存在可被 ML 提取的统计偏差", 不回答"能否盈利"。
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict_3d import (  # noqa: E402  复用同款管线
    load_chronological, build_features, walk_forward,
    N_TEST, N_POSITIONS, N_DIGITS, RANDOM_SEED, PL3_PATH,
)

# ---- 常量(无 magic number) ----
N_PERM = 150                 # 逐位置换次数(远超原 30, 用于稳定零分布 + 参数化 z)
PERM_N_JOBS = 8
HALF = N_TEST // 2           # split-half 切点
OUT_PATH = os.path.join(HERE, "pl3_deepdive_results.json")
PERM_SEED_BASE = 5000        # 与 predict_3d 的 1000 基不重叠
ALPHA = 0.05
N_POS_PL3 = 3                # pl3 内位数
N_TESTS_GLOBAL = 15          # 全盘逐位检验数: set4 + 3d3 + pl3 3 + pl5 5
VIEWS = ("full", "h1", "h2")
LABELS = list(range(N_DIGITS))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p, multi_class="ovr", average="macro", labels=LABELS))


def auc_views(proba: np.ndarray, y_true: np.ndarray) -> dict:
    """单个位置的 full / 前半 / 后半三视图 macro-OvR AUC。"""
    return {
        "full": _auc(y_true, proba),
        "h1": _auc(y_true[:HALF], proba[:HALF]),
        "h2": _auc(y_true[HALF:], proba[HALF:]),
    }


def real_views(fp) -> dict:
    return {pos: auc_views(fp.proba[pos], fp.y_true[pos]) for pos in range(N_POSITIONS)}


def one_perm_views(df, fdf, k: int) -> dict:
    """一次置换: 仅打乱训练标签, 返回各位 full/h1/h2 三视图 AUC。"""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        fp = walk_forward(df, fdf, shuffle_labels=True,
                          rng=np.random.default_rng(RANDOM_SEED + PERM_SEED_BASE + k))
        return {pos: auc_views(fp.proba[pos], fp.y_true[pos]) for pos in range(N_POSITIONS)}


def run_permutations(df, fdf) -> list:
    from joblib import Parallel, delayed, parallel_backend
    with parallel_backend("loky", inner_max_num_threads=1):
        return Parallel(n_jobs=PERM_N_JOBS)(
            delayed(one_perm_views)(df, fdf, k) for k in range(N_PERM))


def _stat(real: float, null: np.ndarray) -> dict:
    mean, std = float(null.mean()), float(null.std())
    z = (real - mean) / std if std > 0 else float("nan")
    param_p = float(0.5 * math.erfc(z / math.sqrt(2))) if not math.isnan(z) else float("nan")
    return {
        "real_auc": round(real, 6), "null_mean": round(mean, 6),
        "null_std": round(std, 6), "null_max": round(float(null.max()), 6),
        "z": round(z, 4), "empirical_p": round(float((null >= real).mean()), 6),
        "empirical_p_floor": round(1.0 / N_PERM, 6),
        "parametric_p_one_sided": round(param_p, 8),
    }


def summarize(rv: dict, perm_list: list) -> dict:
    out = {}
    for pos in range(N_POSITIONS):
        for view in VIEWS:
            null = np.array([p[pos][view] for p in perm_list])
            out[f"pos{pos + 1}_{view}"] = _stat(rv[pos][view], null)
    return out


def mc_framing(summary: dict) -> dict:
    pos3 = summary["pos3_full"]
    p = pos3["parametric_p_one_sided"]
    bonf3, bonf_all = ALPHA / N_POS_PL3, ALPHA / N_TESTS_GLOBAL
    fwer = 1.0 - (1.0 - p) ** N_TESTS_GLOBAL if not math.isnan(p) else float("nan")
    h1, h2 = summary["pos3_h1"], summary["pos3_h2"]
    return {
        "pos3_full_z": pos3["z"], "pos3_full_param_p": p,
        "bonferroni_alpha_within_pl3_3pos": round(bonf3, 6),
        "bonferroni_alpha_global_15tests": round(bonf_all, 6),
        "passes_within_pl3": bool(p < bonf3),
        "passes_global_15tests": bool(p < bonf_all),
        "best_of_15_fwer_adjusted_p": round(fwer, 6),
        "split_half_stable": bool(h1["parametric_p_one_sided"] < ALPHA
                                  and h2["parametric_p_one_sided"] < ALPHA),
        "split_half_h1_auc": h1["real_auc"], "split_half_h2_auc": h2["real_auc"],
        "roi_note": "直选 ROI 恒 -35%~-48%(超几何抽水); 统计旗标即便为真也不可盈利。",
    }


def main():
    print(f"[pl3 deepdive] N_PERM={N_PERM} per-position, split-half @ {HALF}, jobs={PERM_N_JOBS}")
    df = load_chronological(PL3_PATH)
    fdf = build_features(df)
    print(f"[loaded] n_rows={len(df)}  features={fdf.shape[1]}")
    fp = walk_forward(df, fdf, shuffle_labels=False)
    rv = real_views(fp)
    print("[real per-position views]")
    for pos in range(N_POSITIONS):
        v = rv[pos]
        print(f"  pos{pos + 1}: full={v['full']:.4f}  h1={v['h1']:.4f}  h2={v['h2']:.4f}")
    print(f"[permuting] {N_PERM} shuffles on {PERM_N_JOBS} cores ...")
    perm_list = run_permutations(df, fdf)
    summary = summarize(rv, perm_list)
    framing = mc_framing(summary)
    result = {
        "label": "pl3_deepdive", "n_rows": int(len(df)), "n_test": int(N_TEST),
        "n_perm": N_PERM, "split_half_at": HALF, "n_positions": N_POSITIONS,
        "per_position_views": summary, "multiple_comparison": framing,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(framing, ensure_ascii=False, indent=2))
    print(f"\n[saved] {OUT_PATH}")


if __name__ == "__main__":
    main()
