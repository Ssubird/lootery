"""条件分解: GBM AUC 是否只是"窗口冷统计量"的代理?

iid null 28 reps 共享 bit-identical 的真实训练数据(tilt 相同), 只有合成测试
标签不同。按种子重建每个 rep 的合成标签, 计算其"冷统计量":
  - lag1 repeat rate (窗口内 d_t==d_{t-1} 频率)
  - anti-freq 基线 macro-OvR AUC (score = -trailing_freq_w, 无模型)
  - gap 基线 macro-OvR AUC (score = +gap)
回归 stored GBM AUC ~ 冷统计量 → R² 与 real 窗口的条件残差 z。

若 real GBM AUC 落在回归线上 → GBM=窗口冷偏差代理, "信号"=单窗口标签
统计量的一次偏移; 若显著高于回归线 → 模型抽取了冷统计量之外的东西。
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict_3d import (  # noqa: E402
    load_chronological, build_features, PL3_PATH, N_TEST, N_DIGITS, ROLL_WINDOWS,
)

POS = 2  # pos3
REAL_GBM_AUC = 0.5325775097101194
OUT = os.path.join(HERE, "_verify_conditional_decomposition.json")
# (seed, stored_gbm_auc) 对齐: 旧 8 reps 种子 88000+0..7, 新 20 reps 种子 88100+0..19
OLD_IID = json.load(open(os.path.join(HERE, "_verify_counterfactual_results.json"),
                         encoding="utf-8"))["iid_pos3_full_values"]
PARTS = os.path.join(HERE, "_null_ext_parts")


def macro_ovr_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """scores: (n, 10), 与 sequential 镜头同口径的 per-digit OvR 平均."""
    return float(np.mean([roc_auc_score((y == d).astype(int), scores[:, d])
                          for d in range(N_DIGITS)]))


def window_cold_stats(df2, fdf2) -> dict:
    """测试窗标签的冷统计量(全部无模型)."""
    n = len(df2)
    te = np.arange(n - N_TEST, n)
    y = df2[f"d{POS}"].to_numpy(dtype=int)[te]
    lag1 = df2[f"d{POS}"].to_numpy(dtype=int)[te - 1]
    out = {"repeat_rate_lag1": float((y == lag1).mean())}
    for w in ROLL_WINDOWS:
        freq = np.column_stack([
            fdf2[f"freq_p{POS}_d{d}_w{w}"].to_numpy()[te] for d in range(N_DIGITS)])
        out[f"antifreq_auc_w{w}"] = macro_ovr_auc(y, -freq)
    gap = np.column_stack([
        fdf2[f"gap_p{POS}_d{d}"].to_numpy()[te] for d in range(N_DIGITS)])
    out["gap_auc"] = macro_ovr_auc(y, gap)
    return out


def rep_stats(seed: int) -> dict:
    df = load_chronological(PL3_PATH)
    n = len(df)
    rng = np.random.default_rng(seed)
    df2 = df.copy()
    for c in ("d0", "d1", "d2"):
        v = df[c].to_numpy().copy()
        v[n - N_TEST:] = rng.integers(0, N_DIGITS, N_TEST)
        df2[c] = v
    return window_cold_stats(df2, build_features(df2))


def regress(x: np.ndarray, y: np.ndarray, x_real: float) -> dict:
    """OLS y~x, 返回 R² 与 real 点的条件残差 z(基于残差 std, ddof=2)."""
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    s = float(resid.std(ddof=2))
    pred_real = a + b * x_real
    return {
        "slope": float(b), "intercept": float(a),
        "r2": float(1 - resid.var() / y.var()),
        "resid_std": s,
        "pred_real_gbm_auc": float(pred_real),
        "real_resid": float(REAL_GBM_AUC - pred_real),
        "real_resid_z": float((REAL_GBM_AUC - pred_real) / s),
    }


def main():
    from joblib import Parallel, delayed, parallel_backend
    seeds = [88000 + k for k in range(8)] + [88100 + k for k in range(20)]
    new_iid = [json.load(open(os.path.join(PARTS, f"rep_iid_{k}.json"), encoding="utf-8"))
               ["pos3"]["full"] for k in range(20)]
    gbm_auc = np.array(OLD_IID + new_iid)
    assert len(gbm_auc) == len(seeds)

    print("[real window] cold stats:", flush=True)
    df = load_chronological(PL3_PATH)
    real_stats = window_cold_stats(df, build_features(df))
    print(json.dumps(real_stats, indent=2), flush=True)

    print(f"[{len(seeds)} iid reps] rebuilding labels & stats ...", flush=True)
    with parallel_backend("loky", inner_max_num_threads=1):
        stats = Parallel(n_jobs=8, verbose=5)(delayed(rep_stats)(s) for s in seeds)

    result = {"real_gbm_auc": REAL_GBM_AUC, "real_window_stats": real_stats,
              "rep_stats": stats, "gbm_auc_values": gbm_auc.tolist(), "regressions": {}}
    for key in stats[0]:
        x = np.array([r[key] for r in stats])
        result["regressions"][key] = {
            **regress(x, gbm_auc, real_stats[key]),
            "real_x": real_stats[key],
            "null_x_mean": float(x.mean()), "null_x_std": float(x.std(ddof=1)),
            "real_x_z": float((real_stats[key] - x.mean()) / x.std(ddof=1)),
        }
    # 多元: 全部冷统计量一起回归
    X = np.array([[r[k] for k in stats[0]] for r in stats])  # (n_reps, n_stats)
    Xd = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(Xd, gbm_auc, rcond=None)
    resid = gbm_auc - Xd @ coef
    s = float(resid.std(ddof=Xd.shape[1]))
    x_real = np.concatenate([[1.0], [real_stats[k] for k in stats[0]]])
    pred = float(x_real @ coef)
    result["regressions"]["__multivariate__"] = {
        "r2": float(1 - resid.var() / gbm_auc.var()), "resid_std": s,
        "pred_real_gbm_auc": pred, "real_resid": float(REAL_GBM_AUC - pred),
        "real_resid_z": float((REAL_GBM_AUC - pred) / s),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result["regressions"], indent=2), flush=True)
    print(f"[saved] {OUT}", flush=True)


if __name__ == "__main__":
    main()
