"""null 加密: 两类全管线 null 各扩 20 reps, 锁死 null std 的置信区间.

背景: pl3 pos3 real AUC=0.5326 的 z 在三类 null 下分别为
  3.46σ (label-perm, 150 reps, std 0.0097)
  3.66σ (time-shuffle 全管线, 8 reps, std 0.0084)
  2.56σ (iid 测试窗全管线, 8 reps, std 0.0124)
8 reps 的 std 95% CI 宽达 ±50%, 裁决卡在这里。本脚本把两类全管线 null
各加 20 reps (种子与旧 reps 完全错开), 输出合并统计。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict_3d import (  # noqa: E402
    load_chronological, build_features, walk_forward, PL3_PATH,
    N_TEST, N_POSITIONS, N_DIGITS,
)
from pl3_deepdive import auc_views  # noqa: E402

N_NEW_REPS = 20            # 每类 null 新增 reps
SEED_BASE_SHUFFLE = 99100  # 旧 time-shuffle 用 99000+0..7
SEED_BASE_IID = 88100      # 旧 iid 用 88000+0..7
N_JOBS = 12
OUT = os.path.join(HERE, "_verify_null_extension_results.json")
PARTS_DIR = os.path.join(HERE, "_null_ext_parts")  # 每 rep 即时落盘, 杀进程不丢进度
OLD_SHUFFLE = os.path.join(HERE, "_verify_shuffled_data_results.json")
OLD_IID = os.path.join(HERE, "_verify_counterfactual_results.json")
REAL_POS3_FULL = 0.5325775097101194
N_BONFERRONI = 15  # 全盘检验数(pl3/3d/pl5 各位 + pooled)


def run_time_shuffle(k: int) -> dict:
    """与 _verify_shuffled_data_leak_test.run_shuffled 完全一致, 仅种子不同."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        df = load_chronological(PL3_PATH)
        rng = np.random.default_rng(SEED_BASE_SHUFFLE + k)
        perm = rng.permutation(len(df))
        df2 = df.copy()
        for c in ("d0", "d1", "d2"):
            df2[c] = df[c].to_numpy()[perm]
        fdf2 = build_features(df2)
        fp = walk_forward(df2, fdf2, shuffle_labels=False)
        return {f"pos{p+1}": auc_views(fp.proba[p], fp.y_true[p]) for p in range(N_POSITIONS)}


def run_iid_testwindow(k: int) -> dict:
    """与 _verify_counterfactual_iid_testwindow.run_iid_testwindow 完全一致, 仅种子不同."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        df = load_chronological(PL3_PATH)
        n = len(df)
        rng = np.random.default_rng(SEED_BASE_IID + k)
        df2 = df.copy()
        for c in ("d0", "d1", "d2"):
            v = df[c].to_numpy().copy()
            v[n - N_TEST:] = rng.integers(0, N_DIGITS, N_TEST)
            df2[c] = v
        fdf2 = build_features(df2)
        fp = walk_forward(df2, fdf2, shuffle_labels=False)
        return {f"pos{p+1}": auc_views(fp.proba[p], fp.y_true[p]) for p in range(N_POSITIONS)}


def pooled_stats(values: np.ndarray) -> dict:
    n = len(values)
    mean, std = float(values.mean()), float(values.std(ddof=1))
    z = (REAL_POS3_FULL - mean) / std
    from scipy import stats
    p_param = float(stats.norm.sf(z))
    # t 分布更诚实(小样本 std 不确定性)
    p_t = float(stats.t.sf(z, df=n - 1))
    return {
        "n": n, "mean": mean, "std_ddof1": std,
        "max": float(values.max()),
        "z_real": round(z, 3),
        "p_one_sided_normal": p_param,
        "p_one_sided_t": p_t,
        "passes_bonferroni_15_normal": bool(p_param < 0.05 / N_BONFERRONI),
        "passes_bonferroni_15_t": bool(p_t < 0.05 / N_BONFERRONI),
    }


def run_one(kind: str, k: int) -> dict:
    """跑单个 rep 并立即落盘到 parts 目录; 已存在则直接读取(断点续跑)."""
    part = os.path.join(PARTS_DIR, f"rep_{kind}_{k}.json")
    if os.path.exists(part):
        return json.load(open(part, encoding="utf-8"))
    r = run_time_shuffle(k) if kind == "shuffle" else run_iid_testwindow(k)
    with open(part, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False)
    return r


def main():
    from joblib import Parallel, delayed, parallel_backend
    os.makedirs(PARTS_DIR, exist_ok=True)
    done = len(os.listdir(PARTS_DIR))
    print(f"[null extension] {N_NEW_REPS} time-shuffle + {N_NEW_REPS} iid, "
          f"n_jobs={N_JOBS}, resume: {done}/{2*N_NEW_REPS} parts already on disk", flush=True)
    tasks = ([("shuffle", k) for k in range(N_NEW_REPS)]
             + [("iid", k) for k in range(N_NEW_REPS)])
    with parallel_backend("loky", inner_max_num_threads=1):
        reps = Parallel(n_jobs=N_JOBS, verbose=10)(
            delayed(run_one)(kind, k) for kind, k in tasks)
    new_shuffle = [r for (kind, _), r in zip(tasks, reps) if kind == "shuffle"]
    new_iid = [r for (kind, _), r in zip(tasks, reps) if kind == "iid"]

    old_shuffle = json.load(open(OLD_SHUFFLE, encoding="utf-8"))["shuffled_pos3_full_values"]
    old_iid = json.load(open(OLD_IID, encoding="utf-8"))["iid_pos3_full_values"]
    sh_all = np.array(old_shuffle + [r["pos3"]["full"] for r in new_shuffle])
    iid_all = np.array(old_iid + [r["pos3"]["full"] for r in new_iid])
    pooled = np.concatenate([sh_all, iid_all])

    summary = {
        "real_pos3_full": REAL_POS3_FULL,
        "new_shuffle_reps": new_shuffle,
        "new_iid_reps": new_iid,
        "shuffle_combined": pooled_stats(sh_all),
        "iid_combined": pooled_stats(iid_all),
        "all_fullpipeline_combined": pooled_stats(pooled),
        "shuffle_values_all": sh_all.tolist(),
        "iid_values_all": iid_all.tolist(),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("new_shuffle_reps", "new_iid_reps",
                                   "shuffle_values_all", "iid_values_all")},
                     ensure_ascii=False, indent=2))
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
