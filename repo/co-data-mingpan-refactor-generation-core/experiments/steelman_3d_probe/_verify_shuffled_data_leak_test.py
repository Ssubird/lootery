"""决定性泄漏检验: 真实管线跑在"时间打乱"的 pl3 数字序列上。

逻辑: 若 build_features/walk_forward 存在让 rows[t] 信息漏进第 t 行特征的 bug,
则把整段数字序列按行随机重排后, 同一管线的 AUC 仍会虚高(行内泄漏不依赖时间顺序);
若 AUC 回到 0.50 ± null_std, 则代码无行内泄漏, 偏高只能来自真实时间结构。

同时:
  - 复现一次真实顺序的运行, 确认报告中的 pos3 AUC=0.5326 可复现。
  - 该打乱同时构成"完整管线 null"(连特征一起重随机), 其分散度可对照
    label-permutation null 的 std≈0.0097, 检验置换方案是否低估方差。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict_3d import (  # noqa: E402
    load_chronological, build_features, walk_forward, PL3_PATH, N_POSITIONS,
)
from pl3_deepdive import auc_views  # noqa: E402

N_SHUFFLE_REPS = 8
SEED_BASE = 99000
OUT = os.path.join(HERE, "_verify_shuffled_data_results.json")


def run_real_order() -> dict:
    df = load_chronological(PL3_PATH)
    fdf = build_features(df)
    fp = walk_forward(df, fdf, shuffle_labels=False)
    return {f"pos{p+1}": auc_views(fp.proba[p], fp.y_true[p]) for p in range(N_POSITIONS)}


def run_shuffled(k: int) -> dict:
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        df = load_chronological(PL3_PATH)
        rng = np.random.default_rng(SEED_BASE + k)
        perm = rng.permutation(len(df))
        df2 = df.copy()
        # 三位数字按同一行置换(保持行内联合分布), dow/period 保持原时间序
        for c in ("d0", "d1", "d2"):
            df2[c] = df[c].to_numpy()[perm]
        fdf2 = build_features(df2)
        fp = walk_forward(df2, fdf2, shuffle_labels=False)
        return {f"pos{p+1}": auc_views(fp.proba[p], fp.y_true[p]) for p in range(N_POSITIONS)}


def main():
    from joblib import Parallel, delayed, parallel_backend
    print("[1/2] real-order reproduction ...")
    real = run_real_order()
    print(json.dumps(real, indent=2))
    print(f"[2/2] {N_SHUFFLE_REPS} time-shuffled full-pipeline runs ...")
    with parallel_backend("loky", inner_max_num_threads=1):
        reps = Parallel(n_jobs=N_SHUFFLE_REPS)(
            delayed(run_shuffled)(k) for k in range(N_SHUFFLE_REPS))
    pos3_full = np.array([r["pos3"]["full"] for r in reps])
    summary = {
        "real_order": real,
        "shuffled_reps": reps,
        "shuffled_pos3_full_mean": float(pos3_full.mean()),
        "shuffled_pos3_full_std": float(pos3_full.std()),
        "shuffled_pos3_full_values": pos3_full.tolist(),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "shuffled_reps"},
                     ensure_ascii=False, indent=2))
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
