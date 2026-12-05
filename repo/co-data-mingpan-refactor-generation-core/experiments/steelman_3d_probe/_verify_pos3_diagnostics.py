"""统计方法学审计辅助脚本: pl3 pos3 AUC=0.5326 旗标的非平稳性/数据一致性诊断。

只读数据 + 纯统计, 不重训 ML。所有数字真实计算, 不伪造。
输出:
  A. pl3 vs pl5 前3位逐期一致率(按 period 对齐), 不一致样本的时代分布。
  B. pl3 pos3 边际分布: 训练段 vs 最后1000期 chi-square 齐性 + 各自均匀性。
  C. 序列依赖: lag-1 重复率 vs 0.1、10x10 转移矩阵 chi-square(全样本/最后1000)。
  D. 无模型 trailing-frequency 预测器(窗口 30/60/120/240)在最后1000期的
     macro-OvR AUC —— 若 ≈0.53, 则 ML 的 edge 完全可由"追踪漂移边际"解释。
  E. 同样诊断在 pl3 pos1/pos2 与 fc3d pos3 上做对照。
  F. 150 次置换 null_max 与高斯期望 max 的吻合度(尾形检查)。
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

DATA_DIR = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery"
N_TEST = 1000
N_DIGITS = 10
WINDOWS = (30, 60, 120, 240)
LABELS = list(range(N_DIGITS))
OUT = "F:/桌面/彩票预测/co-llm/experiments/steelman_3d_probe/_verify_pos3_diagnostics_results.json"


def load(name: str) -> list[dict]:
    with open(f"{DATA_DIR}/{name}", encoding="utf-8") as f:
        raw = json.load(f)
    return list(reversed(raw))  # 升序


def agreement_pl3_pl5(pl3: list, pl5: list) -> dict:
    m5 = {r["period"]: r["main"] for r in pl5}
    total, agree, mism = 0, 0, []
    for r in pl3:
        p = r["period"]
        if p not in m5:
            continue
        total += 1
        if r["main"] == m5[p][:3]:
            agree += 1
        else:
            mism.append({"period": p, "ts": r["timestamp"][:10],
                         "pl3": r["main"], "pl5_first3": m5[p][:3]})
    yrs = {}
    for x in mism:
        y = x["period"][:4]
        yrs[y] = yrs.get(y, 0) + 1
    return {"aligned": total, "agree": agree, "agree_rate": round(agree / total, 6),
            "n_mismatch": len(mism), "mismatch_by_year": yrs,
            "mismatch_examples": mism[:10],
            "mismatch_in_last_1000_pl3_rows": sum(
                1 for x in mism if x["period"] >= pl3[-N_TEST]["period"])}


def seq_of(rows: list, pos: int) -> np.ndarray:
    return np.array([r["main"][pos] for r in rows], dtype=int)


def marginal_tests(seq: np.ndarray) -> dict:
    train, test = seq[:-N_TEST], seq[-N_TEST:]
    ct_tr = np.bincount(train, minlength=N_DIGITS)
    ct_te = np.bincount(test, minlength=N_DIGITS)
    chi_unif_te = stats.chisquare(ct_te)
    chi_unif_tr = stats.chisquare(ct_tr)
    # 2x10 齐性: train vs test
    table = np.vstack([ct_tr, ct_te])
    chi_hom = stats.chi2_contingency(table)
    # 测试窗内部前/后半齐性(窗内漂移)
    h1 = np.bincount(test[:N_TEST // 2], minlength=N_DIGITS)
    h2 = np.bincount(test[N_TEST // 2:], minlength=N_DIGITS)
    chi_halves = stats.chi2_contingency(np.vstack([h1, h2]))
    return {
        "test_counts": ct_te.tolist(),
        "uniformity_test_window_p": round(float(chi_unif_te.pvalue), 6),
        "uniformity_train_p": round(float(chi_unif_tr.pvalue), 6),
        "train_vs_test_homogeneity_p": round(float(chi_hom.pvalue), 6),
        "test_h1_vs_h2_homogeneity_p": round(float(chi_halves.pvalue), 6),
    }


def serial_tests(seq: np.ndarray) -> dict:
    def block(s: np.ndarray) -> dict:
        rep = float((s[1:] == s[:-1]).mean())
        n = len(s) - 1
        z = (rep - 0.1) / math.sqrt(0.1 * 0.9 / n)
        # 10x10 转移矩阵独立性
        tm = np.zeros((N_DIGITS, N_DIGITS))
        for a, b in zip(s[:-1], s[1:]):
            tm[a, b] += 1
        chi = stats.chi2_contingency(tm)
        return {"n_pairs": n, "repeat_rate": round(rep, 5),
                "repeat_z_vs_0.1": round(z, 3),
                "transition_chi2_p": round(float(chi.pvalue), 6)}
    return {"full": block(seq), "last_1000": block(seq[-N_TEST - 1:])}


def trailing_freq_auc(seq: np.ndarray) -> dict:
    """无模型基线: score_d(t) = 过去 W 期 d 的出现次数(严格 index<t)。"""
    n = len(seq)
    out = {}
    test_idx = np.arange(n - N_TEST, n)
    y_te = seq[test_idx]
    for w in WINDOWS:
        scores = np.zeros((N_TEST, N_DIGITS))
        for i, t in enumerate(test_idx):
            win = seq[t - w:t]
            scores[i] = np.bincount(win, minlength=N_DIGITS)
        # 防止常数列(同分把 AUC 拉 0.5, 无伤)
        probs = (scores + 1e-9) / (scores + 1e-9).sum(1, keepdims=True)
        auc = roc_auc_score(y_te, probs, multi_class="ovr", average="macro", labels=LABELS)
        out[f"w{w}"] = round(float(auc), 6)
    # 4 窗等权融合
    fused = np.zeros((N_TEST, N_DIGITS))
    for w in WINDOWS:
        sc = np.zeros((N_TEST, N_DIGITS))
        for i, t in enumerate(test_idx):
            sc[i] = np.bincount(seq[t - w:t], minlength=N_DIGITS) / w
        fused += sc
    probs = fused / fused.sum(1, keepdims=True)
    out["fused_4w"] = round(float(roc_auc_score(
        y_te, probs, multi_class="ovr", average="macro", labels=LABELS)), 6)
    return out


def gaussian_max_check() -> dict:
    """150 个高斯 null 的期望最大值 ≈ Φ^{-1}(1-1/(N+1)); 对照 deepdive null_max。"""
    with open("F:/桌面/彩票预测/co-llm/experiments/steelman_3d_probe/"
              "pl3_deepdive_results.json", encoding="utf-8") as f:
        dd = json.load(f)
    n_perm = dd["n_perm"]
    exp_max_z = float(stats.norm.ppf(1 - 1 / (n_perm + 1)))
    rows = {}
    for key, v in dd["per_position_views"].items():
        if v["null_std"] <= 0:
            continue
        max_z = (v["null_max"] - v["null_mean"]) / v["null_std"]
        rows[key] = {"null_max_z": round(max_z, 3)}
    return {"n_perm": n_perm, "expected_max_z_if_gaussian": round(exp_max_z, 3),
            "observed_null_max_z_by_cell": rows}


def main():
    pl3, pl5, fc3d = load("pl3_history.json"), load("pl5_history.json"), load("3d_history.json")
    res = {"A_pl3_vs_pl5_first3_agreement": agreement_pl3_pl5(pl3, pl5)}

    diag = {}
    for label, rows, pos in [("pl3_pos3", pl3, 2), ("pl3_pos1", pl3, 0),
                             ("pl3_pos2", pl3, 1), ("pl5_pos3", pl5, 2),
                             ("fc3d_pos3", fc3d, 2)]:
        seq = seq_of(rows, pos)
        diag[label] = {
            "B_marginal": marginal_tests(seq),
            "C_serial": serial_tests(seq),
            "D_trailing_freq_auc_last1000": trailing_freq_auc(seq),
        }
    res["per_sequence_diagnostics"] = diag
    res["F_gaussian_tail_check"] = gaussian_max_check()

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
