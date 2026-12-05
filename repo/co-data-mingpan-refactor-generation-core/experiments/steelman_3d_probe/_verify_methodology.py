"""统计方法学镜头验证脚本 (audit, 只读数据, 不改管线).

检查:
 A. pl3 vs pl5 同期一致性: 全档 + 测试窗(最后1000期)逐期比对, 错配在哪些期.
 B. pl3 pos3 边际非平稳: 分窗 chi-square 均匀性 + 训练段 vs 测试段边际差.
 C. 模型无关基线: 仅用 '过去 W 期 pos3 数字频率' 当预测分数的 macro-OvR AUC.
    若它复现 ~0.53, 则 GBM 学到的是边际漂移而非序列依赖.
 D. 重复行 / 重复期号 / 时间戳异常.
 E. 置换 null 高斯性侧写: 用150次置换的 mean/std/max 与高斯期望比对(读 json).
"""
from __future__ import annotations

import json
import numpy as np
from scipy import stats

DATA = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery/"
N_TEST = 1000
N_DIGITS = 10

def load(name):
    raw = json.load(open(DATA + name, encoding="utf-8"))
    rows = list(reversed(raw))  # 升序
    return rows

pl3 = load("pl3_history.json")
pl5 = load("pl5_history.json")
fc3d = load("3d_history.json")

# ---------- A. pl3 vs pl5 一致性 ----------
print("=" * 70)
print("A. pl3 vs pl5 同期一致性")
pl5_by_period = {r["period"]: r["main"] for r in pl5}
total = match = 0
mismatch_periods = []
for r in pl3:
    p = r["period"]
    if p in pl5_by_period:
        total += 1
        if list(r["main"]) == list(pl5_by_period[p][:3]):
            match += 1
        else:
            mismatch_periods.append((p, r["main"], pl5_by_period[p][:3]))
print(f"  共同期数={total}  一致={match}  一致率={match/total*100:.2f}%")
print(f"  错配期数={len(mismatch_periods)}")
# 错配的时间分布
pl3_periods_sorted = [r["period"] for r in pl3]
idx_of = {p: i for i, p in enumerate(pl3_periods_sorted)}
mismatch_idx = [idx_of[m[0]] for m in mismatch_periods]
n = len(pl3)
in_test = [i for i in mismatch_idx if i >= n - N_TEST]
print(f"  错配落在 pl3 测试窗(最后{N_TEST}期, index>={n-N_TEST}) 的个数 = {len(in_test)}")
if mismatch_periods[:10]:
    print("  前10个错配样例 (period, pl3, pl5[:3]):")
    for m in mismatch_periods[:10]:
        print("   ", m)
if in_test:
    print("  测试窗内错配样例(最多10个):")
    for i in in_test[:10]:
        p = pl3_periods_sorted[i]
        print("   ", p, pl3[i]["main"], pl5_by_period[p][:3])

# ---------- D. 重复行 / 期号 ----------
print("=" * 70)
print("D. 重复期号 / 时间戳")
for name, rows in [("pl3", pl3), ("pl5", pl5), ("3d", fc3d)]:
    ps = [r["period"] for r in rows]
    print(f"  {name}: n={len(ps)} 唯一期号={len(set(ps))} 重复={len(ps)-len(set(ps))}")

# ---------- B. pl3 pos3 边际非平稳 ----------
print("=" * 70)
print("B. 边际非平稳 (pos 下标从1计)")
def marginal_report(rows, label, npos):
    digits = np.array([r["main"] for r in rows], dtype=int)
    n = len(digits)
    test = digits[n - N_TEST:]
    train = digits[: n - N_TEST]
    for pos in range(npos):
        # 训练 vs 测试边际的 chi-square (期望=训练段频率*N_TEST)
        tr_freq = np.bincount(train[:, pos], minlength=N_DIGITS) / len(train)
        te_cnt = np.bincount(test[:, pos], minlength=N_DIGITS)
        chi2, p_unif = stats.chisquare(te_cnt)  # 测试窗 vs 均匀
        exp = tr_freq * N_TEST
        chi2b = ((te_cnt - exp) ** 2 / exp).sum()
        p_tr = 1 - stats.chi2.cdf(chi2b, N_DIGITS - 1)
        print(f"  {label} pos{pos+1}: 测试窗 vs 均匀 chi2={chi2:.1f} p={p_unif:.4g} | "
              f"vs 训练段边际 chi2={chi2b:.1f} p={p_tr:.4g}")
        # 测试窗内部前后半 chi-square (漂移是否在窗内持续)
        h1 = np.bincount(test[:N_TEST//2, pos], minlength=N_DIGITS)
        h2 = np.bincount(test[N_TEST//2:, pos], minlength=N_DIGITS)
        tab = np.vstack([h1, h2])
        chi2c, p_c, *_ = stats.chi2_contingency(tab)
        print(f"           测试窗前/后半边际同质性 chi2={chi2c:.1f} p={p_c:.4g}"
              f"  h1计数={h1.tolist()}  h2计数={h2.tolist()}")
marginal_report(pl3, "pl3", 3)
marginal_report(fc3d, "3d ", 3)
marginal_report(pl5, "pl5", 5)

# ---------- C. 模型无关滚动频率基线 AUC ----------
print("=" * 70)
print("C. 模型无关基线: score = 过去W期该位数字频率 (无ML), macro-OvR AUC @最后1000期")
from sklearn.metrics import roc_auc_score
def rolling_freq_auc(rows, pos, w):
    digits = np.array([r["main"] for r in rows], dtype=int)[:, pos]
    n = len(digits)
    scores = np.zeros((N_TEST, N_DIGITS))
    y = digits[n - N_TEST:]
    for i, t in enumerate(range(n - N_TEST, n)):
        window = digits[t - w: t]
        cnt = np.bincount(window, minlength=N_DIGITS).astype(float)
        scores[i] = cnt / w
    return roc_auc_score(y, scores, multi_class="ovr", average="macro",
                         labels=list(range(N_DIGITS)))

for w in (30, 60, 120, 240, 480):
    line = f"  W={w:4d}: "
    for label, rows, npos in [("pl3", pl3, 3), ("3d", fc3d, 3), ("pl5", pl5, 5)]:
        aucs = [rolling_freq_auc(rows, p, w) for p in range(npos)]
        line += f"{label}=[" + ",".join(f"{a:.4f}" for a in aucs) + "]  "
    print(line)

# 全历史(扩展窗)频率基线: score = 截至 t-1 的全历史频率
def expanding_freq_auc(rows, pos):
    digits = np.array([r["main"] for r in rows], dtype=int)[:, pos]
    n = len(digits)
    scores = np.zeros((N_TEST, N_DIGITS))
    y = digits[n - N_TEST:]
    cnt = np.bincount(digits[: n - N_TEST], minlength=N_DIGITS).astype(float)
    for i, t in enumerate(range(n - N_TEST, n)):
        scores[i] = cnt / cnt.sum()
        cnt[digits[t]] += 1
    return roc_auc_score(y, scores, multi_class="ovr", average="macro",
                         labels=list(range(N_DIGITS)))
line = "  扩展窗全历史频率: "
for label, rows, npos in [("pl3", pl3, 3), ("3d", fc3d, 3), ("pl5", pl5, 5)]:
    aucs = [expanding_freq_auc(rows, p) for p in range(npos)]
    line += f"{label}=[" + ",".join(f"{a:.4f}" for a in aucs) + "]  "
print(line)

# ---------- E. 置换 null 高斯性侧写 ----------
print("=" * 70)
print("E. 置换 null 高斯性 (来自 pl3_deepdive_results.json 的 150 次置换概要)")
dd = json.load(open("F:/桌面/彩票预测/co-llm/experiments/steelman_3d_probe/pl3_deepdive_results.json", encoding="utf-8"))
for key in ("pos1_full", "pos2_full", "pos3_full"):
    s = dd["per_position_views"][key]
    # 150 个高斯样本的期望最大值 ~ mean + std * E[max] , E[max(150)] ≈ 2.55
    e_max = s["null_mean"] + s["null_std"] * 2.55
    print(f"  {key}: null_mean={s['null_mean']} std={s['null_std']} max={s['null_max']}"
          f"  高斯期望max≈{e_max:.4f}  real={s['real_auc']}")
print("done")
