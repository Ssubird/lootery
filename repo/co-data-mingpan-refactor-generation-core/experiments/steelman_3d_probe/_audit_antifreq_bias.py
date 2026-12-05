"""法证审计: 为什么 antifreq 基线在纯 iid 测试标签上 macro-OvR AUC > 0.5?

机制假设(within-window U-statistic coupling):
  freq_p{pos}_d{d}_w{w} 在行 t = 数字 d 在行 [t-w, t-1] 出现次数(不含 t, 无泄漏)。
  但测试窗内每行的 freq 是同一段合成标签自身的滑动计数 → 经验 AUC 是对
  (正例 t, 负例 t') 配对的 U 统计量, 当 |t-t'|<=w 时两者的 score 通过共享
  窗口内容与对方的标签耦合:
    - t<t' 且 y_t=d: 该正例给 F_d(t') 贡献 +1 → 负例 antifreq score 被压低;
    - t'<t 且 y_{t'}!=d: 该负例在 t 的窗口里占一个非 d 槽位 → 正例 freq 偏低。
  两个方向都推高经验 AUC。逐对偏移 ~ Θ(1/sqrt(w)), 受影响配对占比 ~ 2w/N
  → 总偏差 ~ c*sqrt(w)/N_TEST, 随 w 单调上升。

实验:
  E1 minimal: 纯 iid 序列 + 裸滑动计数(不经 build_features), 200 reps
     验证偏差存在且 bias/sqrt(w) 近似常数; 同时解耦对照(独立新标签)应回 0.5。
  E2 full pipeline: 全 iid 合成序列过真实 build_features, 28 reps,
     复现 _verify_conditional_decomposition 报告的 0.508/0.511/0.517/0.525 量级;
     解耦对照(同 features, 独立标签)应回 0.5 → 证明偏差只来自标签-特征同源耦合。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict_3d import (  # noqa: E402
    build_features, N_TEST, N_DIGITS, ROLL_WINDOWS,
)

POS = 2                  # 与 _verify_conditional_decomposition 同: pos3
N_ROWS = 7622            # 与 pl3 等长
N_REPS_PIPELINE = 28     # 与 iid null reps 同量级
N_REPS_MINIMAL = 200
SEED = 424242
OUT = os.path.join(HERE, "_audit_antifreq_bias.json")
# _verify_conditional_decomposition.json 中 28 reps 的实测均值(对照锚点)
REPORTED_NULL_MEANS = {"w30": 0.5083, "w60": 0.5113, "w120": 0.5168, "w240": 0.5255,
                       "gap": 0.5049}


def macro_ovr_auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(np.mean([roc_auc_score((y == d).astype(int), scores[:, d])
                          for d in range(N_DIGITS)]))


def trailing_counts(seq: np.ndarray, w: int) -> np.ndarray:
    """F[t,d] = 数字 d 在 seq[t-w..t-1] 的出现次数(不含 t); t<w 处为 nan。"""
    n = len(seq)
    F = np.full((n, N_DIGITS), np.nan)
    for d in range(N_DIGITS):
        c = np.concatenate([[0.0], np.cumsum((seq == d).astype(float))])
        F[w:, d] = c[w:n] - c[0:n - w] if w < n else np.nan
    return F


def minimal_rep(k: int) -> dict:
    """E1: 裸滑动计数, 不经 build_features。"""
    rng = np.random.default_rng(SEED + 10_000 + k)
    warmup = max(ROLL_WINDOWS)
    seq = rng.integers(0, N_DIGITS, warmup + N_TEST)
    y = seq[warmup:]
    y_indep = rng.integers(0, N_DIGITS, N_TEST)  # 解耦对照标签
    out = {}
    for w in ROLL_WINDOWS:
        F = trailing_counts(seq, w)[warmup:]
        out[f"w{w}_coupled"] = macro_ovr_auc(y, -F)
        out[f"w{w}_decoupled"] = macro_ovr_auc(y_indep, -F)
    return out


def pipeline_rep(k: int) -> dict:
    """E2: 全 iid 序列过真实 build_features, 同 window_cold_stats 口径取数。"""
    rng = np.random.default_rng(SEED + 20_000 + k)
    digits = rng.integers(0, N_DIGITS, (N_ROWS, 3))
    df = pd.DataFrame({"period": np.arange(N_ROWS),
                       "d0": digits[:, 0], "d1": digits[:, 1], "d2": digits[:, 2],
                       "dow": np.zeros(N_ROWS, dtype=int)})
    fdf = build_features(df)
    te = np.arange(N_ROWS - N_TEST, N_ROWS)
    y = digits[te, POS]
    y_indep = rng.integers(0, N_DIGITS, N_TEST)
    out = {}
    for w in ROLL_WINDOWS:
        freq = np.column_stack([fdf[f"freq_p{POS}_d{d}_w{w}"].to_numpy()[te]
                                for d in range(N_DIGITS)])
        out[f"w{w}_coupled"] = macro_ovr_auc(y, -freq)
        out[f"w{w}_decoupled"] = macro_ovr_auc(y_indep, -freq)
    gap = np.column_stack([fdf[f"gap_p{POS}_d{d}"].to_numpy()[te]
                           for d in range(N_DIGITS)])
    out["gap_coupled"] = macro_ovr_auc(y, gap)
    out["gap_decoupled"] = macro_ovr_auc(y_indep, gap)
    return out


def summarize(reps: list[dict]) -> dict:
    keys = reps[0].keys()
    out = {}
    for key in keys:
        x = np.array([r[key] for r in reps])
        se = float(x.std(ddof=1) / np.sqrt(len(x)))
        out[key] = {"mean": round(float(x.mean()), 5),
                    "se": round(se, 5),
                    "z_vs_0.5": round(float((x.mean() - 0.5) / se), 2)}
    return out


def scaling_check(summary: dict, suffix: str) -> dict:
    """bias ~ c*sqrt(w)/N 预测: bias/sqrt(w) 应近似常数。"""
    out = {}
    for w in ROLL_WINDOWS:
        bias = summary[f"w{w}_{suffix}"]["mean"] - 0.5
        out[f"w{w}"] = {"bias": round(bias, 5),
                        "bias_over_sqrt_w": round(bias / np.sqrt(w), 6)}
    return out


def main():
    from joblib import Parallel, delayed, parallel_backend

    print(f"[E1 minimal] {N_REPS_MINIMAL} reps, bare trailing counts ...", flush=True)
    with parallel_backend("loky", inner_max_num_threads=1):
        e1 = Parallel(n_jobs=8)(delayed(minimal_rep)(k) for k in range(N_REPS_MINIMAL))
    e1_sum = summarize(e1)
    print(json.dumps(e1_sum, indent=2), flush=True)

    print(f"[E2 pipeline] {N_REPS_PIPELINE} reps, real build_features ...", flush=True)
    with parallel_backend("loky", inner_max_num_threads=1):
        e2 = Parallel(n_jobs=8)(delayed(pipeline_rep)(k) for k in range(N_REPS_PIPELINE))
    e2_sum = summarize(e2)
    print(json.dumps(e2_sum, indent=2), flush=True)

    result = {
        "reported_null_means_for_reference": REPORTED_NULL_MEANS,
        "e1_minimal_summary": e1_sum,
        "e1_scaling_coupled": scaling_check(e1_sum, "coupled"),
        "e2_pipeline_summary": e2_sum,
        "e2_scaling_coupled": scaling_check(e2_sum, "coupled"),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("[scaling, E1 coupled] bias/sqrt(w):",
          json.dumps(result["e1_scaling_coupled"], indent=2), flush=True)
    print(f"[saved] {OUT}", flush=True)


if __name__ == "__main__":
    main()
