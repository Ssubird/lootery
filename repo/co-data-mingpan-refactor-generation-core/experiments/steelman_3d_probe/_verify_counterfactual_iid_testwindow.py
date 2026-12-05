"""决定性反事实: 真实模型 × 保证-iid 的测试标签。

构造: 训练区(前 6622 行)保持真实 pl3 序列不变 → 第一块模型与真实运行
完全一致(HGBC 确定性), 后续块的训练集仅混入少量合成测试行。
把最后 1000 期数字替换成 iid uniform 重采样 → 重建特征 → 标准 walk_forward。

若真实模型在 iid 标签上 pooled AUC 仍 ≈0.52-0.53 → 0.5326 全部来自
"模型对近期频率/gap 的 tilt × 池化 AUC 反馈"机械偏差(ARTIFACT);
若 ≈0.50 → 真实模型无机械偏差, 0.5326 反映 pl3 序列的真实时间结构。

附: 直接探测真实第一块模型的 tilt 方向:
corr(p_d(t), freq_d_w(t)) 与 corr(p_d(t), gap_d(t)) (跨测试行与 d)。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict_3d import (  # noqa: E402
    load_chronological, build_features, walk_forward, make_model,
    PL3_PATH, N_TEST, N_POSITIONS, N_DIGITS, ROLL_WINDOWS, LAG_K,
)
from pl3_deepdive import auc_views  # noqa: E402

N_REPS = 8
SEED_BASE = 88000
OUT = os.path.join(HERE, "_verify_counterfactual_results.json")


def run_iid_testwindow(k: int) -> dict:
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        df = load_chronological(PL3_PATH)
        n = len(df)
        rng = np.random.default_rng(SEED_BASE + k)
        df2 = df.copy()
        for c in ("d0", "d1", "d2"):
            v = df[c].to_numpy().copy()
            v[n - N_TEST:] = rng.integers(0, N_DIGITS, N_TEST)  # 测试窗→iid
            df2[c] = v
        fdf2 = build_features(df2)
        fp = walk_forward(df2, fdf2, shuffle_labels=False)
        return {f"pos{p+1}": auc_views(fp.proba[p], fp.y_true[p]) for p in range(N_POSITIONS)}


def probe_first_block_tilt() -> dict:
    """真实第一块模型(与真实运行 bit-identical)对 freq/gap 特征的 tilt。"""
    df = load_chronological(PL3_PATH)
    fdf = build_features(df)
    n = len(df)
    test_start = n - N_TEST
    warmup = max(ROLL_WINDOWS) + LAG_K + 1
    X_all = fdf.to_numpy(dtype=float)
    tr = (np.arange(n) < test_start) & (np.arange(n) >= warmup)
    tr &= ~np.isnan(X_all).any(axis=1)
    fit_predict = make_model()
    te = np.arange(test_start, n)  # 整个测试窗用第一块模型打分(仅探测 tilt 用)
    cols = list(fdf.columns)
    out = {}
    for pos in [2]:  # pos3
        y_tr = df[f"d{pos}"].to_numpy(dtype=int)[tr]
        p = fit_predict(X_all[tr], y_tr, X_all[te])  # (1000,10)
        for w in ROLL_WINDOWS:
            cs, ps_ = [], []
            for d in range(N_DIGITS):
                f = fdf[f"freq_p{pos}_d{d}_w{w}"].to_numpy()[te]
                cs.append(np.corrcoef(f, p[:, d])[0, 1])
            out[f"corr_proba_vs_freq_w{w}"] = round(float(np.mean(cs)), 5)
        gs = []
        for d in range(N_DIGITS):
            g = fdf[f"gap_p{pos}_d{d}"].to_numpy()[te]
            gs.append(np.corrcoef(g, p[:, d])[0, 1])
        out["corr_proba_vs_gap"] = round(float(np.mean(gs)), 5)
    return out


def main():
    print("[tilt probe] real first-block model, pos3:")
    tilt = probe_first_block_tilt()
    print(json.dumps(tilt, indent=2))
    from joblib import Parallel, delayed, parallel_backend
    print(f"[counterfactual] {N_REPS} iid-test-window runs ...")
    with parallel_backend("loky", inner_max_num_threads=1):
        reps = Parallel(n_jobs=N_REPS)(
            delayed(run_iid_testwindow)(k) for k in range(N_REPS))
    pos3 = np.array([r["pos3"]["full"] for r in reps])
    summary = {
        "tilt_probe_pos3": tilt,
        "iid_testwindow_reps": reps,
        "iid_pos3_full_mean": float(pos3.mean()),
        "iid_pos3_full_std": float(pos3.std()),
        "iid_pos3_full_values": pos3.tolist(),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "iid_testwindow_reps"},
                     ensure_ascii=False, indent=2))
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
