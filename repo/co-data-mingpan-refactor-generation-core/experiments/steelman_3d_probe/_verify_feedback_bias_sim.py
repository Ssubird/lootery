"""量化 '自适应 scorer + 时间池化 AUC' 在严格 iid 下的偏移(反馈机制)。

机制: scorer 用最近 w 期频率(测试窗内会吃到更早测试行的标签)。
对 iid 序列, cold-hand scorer(score_d = -freq_d) 与 hot-hand(+freq_d)
的 pooled macro-AUC 期望与方差 — 若显著偏离 0.5, 则
predict_3d 的 label-permutation null(逐块独立重洗→无持续 tilt)会低估真实
统计量在 H0 下的方差, z=3.46 被夸大。

纯 numpy 模拟, 无 GBM; 同时给 mixed 多窗口版本。
"""
import numpy as np
from sklearn.metrics import roc_auc_score

N_ROWS = 7622
N_TEST = 1000
N_DIGITS = 10
WINDOWS = (30, 60, 120, 240)
N_SIM = 200
LABELS = list(range(N_DIGITS))


def freq_scores(seq: np.ndarray, w: int) -> np.ndarray:
    """score[t, d] = count of d in seq[t-w..t-1] (与 build_features 同口径)。"""
    n = len(seq)
    past = np.roll(seq, 1).astype(float)
    past[0] = np.nan
    out = np.zeros((n, N_DIGITS))
    for d in range(N_DIGITS):
        ind = (past == d).astype(float)
        ind[np.isnan(past)] = 0.0
        c = np.cumsum(ind)
        r = c.copy()
        r[w:] = c[w:] - c[:-w]
        out[:, d] = r
    return out


def macro_auc(y, s):
    return float(roc_auc_score(y, s, multi_class="ovr", average="macro", labels=LABELS))


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


rng = np.random.default_rng(2026)
res = {k: [] for k in ("cold240", "hot240", "cold_multi", "gap_cold")}
for sim in range(N_SIM):
    seq = rng.integers(0, N_DIGITS, N_ROWS)
    y_te = seq[-N_TEST:]
    sc240 = freq_scores(seq, 240)[-N_TEST:]
    # cold-hand: 频率越低分越高(标准化成概率仅为形式, AUC 只看序)
    res["cold240"].append(macro_auc(y_te, softmax(-0.5 * sc240)))
    res["hot240"].append(macro_auc(y_te, softmax(0.5 * sc240)))
    multi = sum(freq_scores(seq, w)[-N_TEST:] * (240.0 / w) for w in WINDOWS)
    res["cold_multi"].append(macro_auc(y_te, softmax(-0.1 * multi)))
    # gap 版 cold-hand: 距上次出现越久分越高
    gap = np.zeros((N_ROWS, N_DIGITS))
    last = np.full(N_DIGITS, -1)
    for t in range(N_ROWS):
        for d in range(N_DIGITS):
            gap[t, d] = t - last[d] if last[d] >= 0 else 100
        last[seq[t]] = t
    res["gap_cold"].append(macro_auc(y_te, softmax(0.05 * gap[-N_TEST:])))

print(f"iid 模拟 {N_SIM} 次, n_test={N_TEST} (固定 scorer, 无训练):")
for k, v in res.items():
    a = np.array(v)
    print(f"  {k:11s}: mean={a.mean():.5f}  std={a.std():.5f}  "
          f"min={a.min():.4f}  max={a.max():.4f}")
print("\n对照: label-permutation null std = 0.0097 (pl3_deepdive pos3_full)")
print("若上面 mean 显著 != 0.5 → 持续 tilt + 池化 AUC 在 iid 下有系统偏移;")
print("若 mean≈0.5 且 std≈0.0097 → 反馈机制不成立, 偏高需另寻解释。")
