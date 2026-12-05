"""模型无关序列依赖检验 + 真实 walk-forward 的 AUC 分解 (审计用).

Part 1 (模型无关, 快):
  - lag-k 转移独立性 chi-square (k=1..5), 分 train/test 段, pl3/pl5/3d 全位.
  - repeat rate P(d_t == d_{t-k}) vs 0.10.
  - 互信息 I(d_t; d_{t-1}).
Part 2 (一次真实 walk-forward, 慢):
  - pl3 各位 per-digit OvR AUC 分解 (信号集中在哪几个数字?).
  - pos3 按 100 期分块的 AUC 时间序列 (信号是否全程存在?).
  - pos3 预测概率与 lag1 onehot / gap 特征的关联 (模型在用什么).
"""
from __future__ import annotations

import json
import sys
import os
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from predict_3d import load_chronological, build_features, walk_forward, PL3_PATH, N_TEST

DATA = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery/"
N_DIGITS = 10

def seq_of(name, pos):
    raw = json.load(open(DATA + name, encoding="utf-8"))
    rows = list(reversed(raw))
    return np.array([r["main"][pos] for r in rows], dtype=int)

print("=" * 70)
print("Part1A. lag-k 转移独立性 chi-square (10x10 列联表)")
for name, npos, label in [("pl3_history.json", 3, "pl3"), ("3d_history.json", 3, "3d")]:
    for pos in range(npos):
        s = seq_of(name, pos)
        n = len(s)
        for seg, lo, hi in [("train", 0, n - N_TEST), ("test", n - N_TEST, n)]:
            x = s[lo:hi]
            line = f"  {label} pos{pos+1} {seg}: "
            for k in (1, 2, 3):
                a, b = x[:-k], x[k:]
                tab = np.zeros((N_DIGITS, N_DIGITS))
                for i in range(len(a)):
                    tab[a[i], b[i]] += 1
                chi2, p, dof, _ = stats.chi2_contingency(tab)
                line += f"k={k}: chi2={chi2:.0f} p={p:.4g}  "
            print(line)

print("=" * 70)
print("Part1B. repeat rate P(d_t == d_{t-k}) (iid 期望 0.100)")
for name, npos, label in [("pl3_history.json", 3, "pl3"), ("3d_history.json", 3, "3d")]:
    for pos in range(npos):
        s = seq_of(name, pos)
        n = len(s)
        x = s[n - N_TEST:]
        rates = [float((x[k:] == x[:-k]).mean()) for k in (1, 2, 3, 4, 5)]
        se = (0.1 * 0.9 / (N_TEST - 1)) ** 0.5
        print(f"  {label} pos{pos+1} test: " + "  ".join(
            f"k={k}:{r:.4f}({(r-0.1)/se:+.1f}σ)" for k, r in zip((1,2,3,4,5), rates)))

print("=" * 70)
print("Part2. 真实 walk-forward 一次 (pl3), AUC 分解")
df = load_chronological(PL3_PATH)
fdf = build_features(df)
fp = walk_forward(df, fdf, shuffle_labels=False)

for pos in range(3):
    y, p = fp.y_true[pos], fp.proba[pos]
    per_digit = []
    for d in range(N_DIGITS):
        yd = (y == d).astype(int)
        per_digit.append(roc_auc_score(yd, p[:, d]))
    macro = float(np.mean(per_digit))
    print(f"  pos{pos+1} macro={macro:.4f} per-digit AUC: " +
          " ".join(f"d{d}={a:.3f}" for d, a in enumerate(per_digit)))

print("  pos3 按 100 期分块 macro-AUC:")
y3, p3 = fp.y_true[2], fp.proba[2]
for b in range(10):
    sl = slice(b * 100, (b + 1) * 100)
    try:
        a = roc_auc_score(y3[sl], p3[sl], multi_class="ovr", average="macro",
                          labels=list(range(N_DIGITS)))
        print(f"    block{b} (test idx {b*100}-{(b+1)*100-1}): {a:.4f}")
    except ValueError as e:
        print(f"    block{b}: AUC失败 {e}")

# 模型预测倾向: 预测的 top1 是否系统性偏向/偏离 lag1 数字
top1 = p3.argmax(1)
lag1 = np.roll(seq_of("pl3_history.json", 2), 1)[-N_TEST:]
print(f"  pos3: P(top1==lag1数字)={float((top1==lag1).mean()):.4f} (无偏好≈0.1)")
print(f"  pos3: P(真值==lag1)={float((y3==lag1).mean()):.4f}")
# 模型给 lag1 数字的平均概率 vs 0.1
p_on_lag1 = p3[np.arange(N_TEST), lag1]
print(f"  pos3: 模型给 lag1 数字的平均概率={float(p_on_lag1.mean()):.4f} (无信息=0.1)")
# 给真值的平均概率
p_on_true = p3[np.arange(N_TEST), y3]
print(f"  pos3: 模型给真值的平均概率={float(p_on_true.mean()):.4f} (无信息=0.1)")
print("done")
