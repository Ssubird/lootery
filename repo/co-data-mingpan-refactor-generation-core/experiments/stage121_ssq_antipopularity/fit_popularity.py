"""Stage121: 双色球反流行守号模型 — 拟合中国彩民扎堆行为.

模型: 二等奖注数 n2 ~ Poisson(投注注数 × 组合流行度), GLM log link, exposure=sales/2。
流行度 = exp(α + Σ红球系数 + 模式特征系数)。这预测的是**人的行为**(可预测),
不是开奖号码(已证 iid 不可预测)。蓝球流行度独立估计: E[n1/(n1+n2)] per 蓝球
(= 中6红人群里选该蓝球的比例, 无需 offset)。

验证: 时间外推 OOS (train<=2023, test 2024+), 新旧时代系数稳定性。
"""
import json
import math
import os

import numpy as np
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
PRIZE = os.path.join(HERE, "_fetch", "ssq_prize_history.json")
OUT = os.path.join(HERE, "model_fit.json")
RECENT_FROM = "2016001"   # 主拟合窗口: 近 10 年行为
OOS_SPLIT = "2024001"     # 时间外推验证切点
N_RED, N_BLUE = 33, 16
TICKET_PRICE = 2.0


def pattern_features(reds: list[int], prev: list[int] | None) -> dict:
    r = sorted(reds)
    diffs = {b - a for i, a in enumerate(r) for b in r[i + 1:]}
    gaps = [b - a for a, b in zip(r, r[1:])]
    return {
        "sum_z": (sum(r) - 102.0) / 21.0,                # 均值 102, 尺度归一
        "consec_pairs": float(sum(1 for g in gaps if g == 1)),
        "same_tail_pairs": float(sum(1 for i, a in enumerate(r) for b in r[i + 1:]
                                     if (b - a) % 10 == 0)),
        "ac_value": float(len(diffs) - 5),
        "all_birthday": 1.0 if r[-1] <= 31 else 0.0,
        "prev_overlap": float(len(set(r) & set(prev))) if prev else 0.0,
        "is_ap": 1.0 if len(set(gaps)) == 1 else 0.0,    # 等差数列
    }


PATTERN_KEYS = ["sum_z", "consec_pairs", "same_tail_pairs", "ac_value",
                "all_birthday", "prev_overlap", "is_ap"]  # clusters=6-连号对 完全共线已剔除


def load_rows() -> list[dict]:
    raw = json.load(open(PRIZE, encoding="utf-8"))
    raw = [p for p in raw if int(p["sales"] or 0) > 0 and p["n2"] >= 0]
    raw.sort(key=lambda p: p["period"])           # 旧→新
    prev = None
    rows = []
    for p in raw:
        rows.append({"period": "20" + p["period"], "reds": sorted(p["reds"]),
                     "blue": p["blue"], "n1": p["n1"], "n2": p["n2"],
                     "bets": int(p["sales"]) / TICKET_PRICE,
                     "feats": pattern_features(p["reds"], prev)})
        prev = p["reds"]
    return rows


def design_matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.zeros((len(rows), N_RED + len(PATTERN_KEYS)))
    for i, r in enumerate(rows):
        for k in r["reds"]:
            X[i, k - 1] = 1.0
        for j, key in enumerate(PATTERN_KEYS):
            X[i, N_RED + j] = r["feats"][key]
    y = np.array([r["n2"] for r in rows], dtype=float)
    exposure = np.array([r["bets"] for r in rows])
    return X, y, exposure


def fit_glm(rows: list[dict]) -> sm.GLM:
    X, y, exposure = design_matrix(rows)
    # 不加截距: 红球指示和恒=6, 截距会与其共线; 33 个红球系数自带基线。
    # fit_regularized 在 Poisson+exposure 下数值发散, 用标准 IRLS。
    model = sm.GLM(y, X, family=sm.families.Poisson(), exposure=exposure)
    return model.fit(maxiter=300)


def predict_rate(res, rows: list[dict]) -> np.ndarray:
    X, _, _ = design_matrix(rows)
    return np.exp(X @ res.params)


def oos_validation(rows: list[dict]) -> dict:
    train = [r for r in rows if RECENT_FROM <= r["period"] < OOS_SPLIT]
    test = [r for r in rows if r["period"] >= OOS_SPLIT]
    res = fit_glm(train)
    pred = predict_rate(res, test)
    actual = np.array([r["n2"] / r["bets"] for r in test])
    from scipy.stats import spearmanr
    rho, pval = spearmanr(pred, actual)
    # 分位 lift: 预测最冷 20% vs 最热 20% 的实际扎堆比
    q = np.quantile(pred, [0.2, 0.8])
    cold = actual[pred <= q[0]].mean()
    hot = actual[pred >= q[1]].mean()
    return {"n_train": len(train), "n_test": len(test),
            "spearman_rho": round(float(rho), 4), "spearman_p": float(pval),
            "lift_hot_vs_cold_actual": round(float(hot / cold), 3)}


def blue_popularity(rows: list[dict]) -> dict:
    """E[n1/(n1+n2)] per 蓝球 = 中6红人群选该蓝的比例; 均匀基准 1/16=6.25%."""
    shares = {b: [] for b in range(1, N_BLUE + 1)}
    for r in rows:
        tot = r["n1"] + r["n2"]
        if tot >= 20:                       # 样本量过滤, 避免小分母噪声
            shares[r["blue"]].append(r["n1"] / tot)
    return {b: {"mean_share": round(float(np.mean(v)), 5), "n_draws": len(v),
                "vs_uniform": round(float(np.mean(v) * N_BLUE), 3)}
            for b, v in shares.items() if v}


def era_stability(rows: list[dict]) -> dict:
    old = [r for r in rows if r["period"] < RECENT_FROM]
    new = [r for r in rows if r["period"] >= RECENT_FROM]
    b_old = fit_glm(old).params[:N_RED]
    b_new = fit_glm(new).params[:N_RED]
    return {"red_coef_corr_old_vs_new": round(float(np.corrcoef(b_old, b_new)[0, 1]), 4)}


def main():
    rows = load_rows()
    print(f"[load] {len(rows)} draws, {rows[0]['period']} → {rows[-1]['period']}", flush=True)
    print("[oos] time-forward validation ...", flush=True)
    oos = oos_validation(rows)
    print(json.dumps(oos), flush=True)
    print("[era] coefficient stability old(03-15) vs new(16-26) ...", flush=True)
    era = era_stability(rows)
    print(json.dumps(era), flush=True)
    print("[fit] final model on recent era ...", flush=True)
    recent = [r for r in rows if r["period"] >= RECENT_FROM]
    res = fit_glm(recent)
    names = [f"red_{k}" for k in range(1, N_RED + 1)] + PATTERN_KEYS
    coefs = {n: round(float(c), 5) for n, c in zip(names, res.params)}
    blue = blue_popularity(recent)
    out = {"fit_window": f"{recent[0]['period']}-{recent[-1]['period']}",
           "n_draws_fit": len(recent), "coefficients": coefs,
           "oos_validation": oos, "era_stability": era,
           "blue_popularity": blue,
           "notes": ["响应=二等奖注数(红球组合流行度的直接观测), exposure=销售额/2",
                     "预测对象是彩民行为不是开奖号码; 开奖号码 iid 已由本项目证实",
                     "复式/胆拖使 sales/2 高估单式注数, 仅影响截距不影响相对流行度"]}
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    hot = sorted(range(1, 34), key=lambda k: -coefs[f"red_{k}"])[:5]
    cold = sorted(range(1, 34), key=lambda k: coefs[f"red_{k}"])[:5]
    print("hot reds:", hot, "cold reds:", cold)
    print("pattern coefs:", {k: coefs[k] for k in PATTERN_KEYS})
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
