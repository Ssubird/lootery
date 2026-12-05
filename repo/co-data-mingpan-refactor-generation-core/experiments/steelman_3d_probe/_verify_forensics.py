# -*- coding: utf-8 -*-
"""数据法证: 不经 ML, 直接检验 pl3/fc3d/pl5 pos3 序列是否存在时间结构。

任务:
  1. 卡方拟合优度 vs 均匀(全史 + 最后1000期)。
  2. 滚动 240 期频率漂移 / 非平稳(分段卡方 + CUSUM with shuffle null)。
  3. 最后1000期: lag1-5 自相关(指示向量) + lag-k 转移表卡方(df=81)。
  4. 负对照 fc3d pos3; 5. pl5 文件 pos3 交叉验证。
  6. 效应量推算: macro-OvR AUC 0.533 需要多大转移结构, 直接统计可见幅度够不够。
附加: 文件完整性(重复期号/pl3-pl5 同期一致性/连续重号率)、跨位 lag 依赖、dow 依赖、
      纯历史 Markov/freq 预测器在最后1000期的真实 AUC。
铁律: 全部真跑, 不伪造。
"""
from __future__ import annotations

import json
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

RAW = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery"
N_DIGITS = 10
N_TEST = 1000
BLOCK = 240
LAGS = (1, 2, 3, 4, 5)
N_SHUFFLE = 500
SEED = 20260610
OUT_PATH = "F:/桌面/彩票预测/co-llm/experiments/steelman_3d_probe/_verify_forensics_results.json"


def load(name: str):
    with open(f"{RAW}/{name}", encoding="utf-8") as f:
        raw = json.load(f)
    rows = list(reversed(raw))  # 磁盘降序 → 升序
    periods = [r["period"] for r in rows]
    assert periods[0] < periods[-1]
    mains = np.array([r["main"] for r in rows], dtype=int)
    ts = [r["timestamp"] for r in rows]
    return periods, mains, ts


def chi2_gof(seq: np.ndarray) -> dict:
    obs = np.bincount(seq, minlength=N_DIGITS)
    chi2, p = stats.chisquare(obs)
    return {"n": int(len(seq)), "counts": obs.tolist(),
            "chi2": round(float(chi2), 3), "df": N_DIGITS - 1, "p": round(float(p), 6)}


def block_homogeneity(seq: np.ndarray, block: int = BLOCK) -> dict:
    nb = len(seq) // block
    tab = np.array([np.bincount(seq[i * block:(i + 1) * block], minlength=N_DIGITS)
                    for i in range(nb)])
    chi2, p, df, _ = stats.chi2_contingency(tab)
    return {"n_blocks": nb, "block": block, "chi2": round(float(chi2), 3),
            "df": int(df), "p": round(float(p), 6)}


def cusum_stat(seq: np.ndarray) -> float:
    """所有数字指示序列的 max Brownian-bridge CUSUM(取 10 数字最大值)。"""
    n = len(seq)
    best = 0.0
    for d in range(N_DIGITS):
        x = (seq == d).astype(float)
        ph = x.mean()
        denom = np.sqrt(n * ph * (1 - ph)) if 0 < ph < 1 else 1.0
        c = np.abs(np.cumsum(x - ph)).max() / denom
        best = max(best, float(c))
    return best


def cusum_test(seq: np.ndarray, rng: np.random.Generator) -> dict:
    real = cusum_stat(seq)
    null = np.array([cusum_stat(rng.permutation(seq)) for _ in range(N_SHUFFLE)])
    return {"real_max_cusum": round(real, 4),
            "null_mean": round(float(null.mean()), 4),
            "null_p95": round(float(np.percentile(null, 95)), 4),
            "empirical_p": round(float((null >= real).mean()), 4)}


def lag_transition_chi2(seq: np.ndarray, lag: int) -> dict:
    a, b = seq[:-lag], seq[lag:]
    tab = np.zeros((N_DIGITS, N_DIGITS), dtype=int)
    np.add.at(tab, (a, b), 1)
    chi2, p, df, _ = stats.chi2_contingency(tab)
    return {"lag": lag, "n_pairs": int(len(a)), "chi2": round(float(chi2), 3),
            "df": int(df), "p": round(float(p), 6)}


def indicator_autocorr(seq: np.ndarray, lag: int) -> dict:
    """每数字指示序列 lag-k Pearson 自相关; z=r*sqrt(n), 汇总 sum(z^2)~约chi2(9)。"""
    n = len(seq) - lag
    zs = []
    for d in range(N_DIGITS):
        x = (seq == d).astype(float)
        r = np.corrcoef(x[:-lag], x[lag:])[0, 1]
        zs.append(float(r * np.sqrt(n)))
    chi2 = float(np.sum(np.square(zs)))
    return {"lag": lag, "per_digit_z": [round(z, 3) for z in zs],
            "max_abs_z": round(max(abs(z) for z in zs), 3),
            "sum_z2_approx_chi2_9": round(chi2, 3),
            "p_chi2_9": round(float(stats.chi2.sf(chi2, 9)), 6)}


def cross_lag_chi2(target: np.ndarray, source: np.ndarray, lag: int) -> dict:
    """target_t vs source_{t-lag} 列联表卡方(跨位依赖)。"""
    a, b = source[:-lag], target[lag:]
    tab = np.zeros((N_DIGITS, N_DIGITS), dtype=int)
    np.add.at(tab, (a, b), 1)
    chi2, p, df, _ = stats.chi2_contingency(tab)
    return {"chi2": round(float(chi2), 3), "df": int(df), "p": round(float(p), 6)}


def dow_chi2(seq: np.ndarray, ts: list) -> dict:
    import datetime as dt
    dows = np.array([dt.datetime.fromisoformat(t).weekday() for t in ts])
    tab = np.zeros((7, N_DIGITS), dtype=int)
    np.add.at(tab, (dows, seq), 1)
    keep = tab.sum(axis=1) > 0
    chi2, p, df, _ = stats.chi2_contingency(tab[keep])
    return {"n_dows_present": int(keep.sum()), "chi2": round(float(chi2), 3),
            "df": int(df), "p": round(float(p), 6)}


def simple_predictor_auc(seq: np.ndarray, rng: np.random.Generator) -> dict:
    """纯历史统计预测器(无 ML)在最后1000期的 macro-OvR AUC + 标签 shuffle null。"""
    n = len(seq)
    t0 = n - N_TEST
    y = seq[t0:]
    # Markov lag-1: 训练段转移表(Laplace+1)
    tab = np.ones((N_DIGITS, N_DIGITS))
    np.add.at(tab, (seq[: t0 - 1], seq[1:t0]), 1)
    T = tab / tab.sum(axis=1, keepdims=True)
    markov = T[seq[t0 - 1: n - 1]]
    # freq240: 过去240期频率
    freq = np.zeros((N_TEST, N_DIGITS))
    for i, t in enumerate(range(t0, n)):
        freq[i] = np.bincount(seq[t - BLOCK: t], minlength=N_DIGITS) / BLOCK
    out = {}
    for name, score in (("markov_lag1", markov), ("freq240", freq)):
        real = roc_auc_score(y, score, multi_class="ovr", average="macro",
                             labels=list(range(N_DIGITS)))
        null = np.array([
            roc_auc_score(rng.permutation(y), score, multi_class="ovr",
                          average="macro", labels=list(range(N_DIGITS)))
            for _ in range(200)])
        out[name] = {"auc": round(float(real), 5),
                     "null_mean": round(float(null.mean()), 5),
                     "null_std": round(float(null.std()), 5),
                     "z": round(float((real - null.mean()) / null.std()), 3)}
    return out


def effect_size_calibration(rng: np.random.Generator) -> dict:
    """模拟: 一阶 Markov 链, 转移行 = 0.1*(1+delta), 求 macro AUC=0.533 所需幅度,
    以及该幅度下 n=1000 / n=6621 的期望 lag-1 转移卡方。oracle scorer = 真转移行。"""
    def one(scale: float, n: int) -> tuple[float, float]:
        d = rng.standard_normal((N_DIGITS, N_DIGITS))
        d -= d.mean(axis=1, keepdims=True)
        T = 0.1 * (1.0 + scale * d)
        T = np.clip(T, 1e-4, None)
        T /= T.sum(axis=1, keepdims=True)
        seq = np.zeros(n + 1, dtype=int)
        seq[0] = rng.integers(N_DIGITS)
        for t in range(1, n + 1):
            seq[t] = rng.choice(N_DIGITS, p=T[seq[t - 1]])
        y, score = seq[1:], T[seq[:-1]]
        auc = roc_auc_score(y, score, multi_class="ovr", average="macro",
                            labels=list(range(N_DIGITS)))
        a, b = seq[:-1], seq[1:]
        tab = np.zeros((N_DIGITS, N_DIGITS), dtype=int)
        np.add.at(tab, (a, b), 1)
        chi2 = stats.chi2_contingency(tab)[0]
        return float(auc), float(chi2)

    res = {}
    for scale in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
        aucs, chis1k, chis66 = [], [], []
        for _ in range(12):
            a, c = one(scale, N_TEST)
            aucs.append(a)
            chis1k.append(c)
        for _ in range(6):
            a, c = one(scale, 6621)
            chis66.append(c)
        res[f"scale_{scale}"] = {
            "rms_delta_per_cell": scale,
            "oracle_macro_auc_n1000_mean": round(float(np.mean(aucs)), 5),
            "chi2_lag1_n1000_mean": round(float(np.mean(chis1k)), 1),
            "chi2_lag1_n6621_mean": round(float(np.mean(chis66)), 1),
            "chi2_df": 81}
    return res


def integrity(periods, mains, periods5, mains5) -> dict:
    dup = len(periods) - len(set(periods))
    # pl3 vs pl5 同期前三位一致性
    m5 = {p: tuple(m[:3]) for p, m in zip(periods5, mains5)}
    shared = [p for p in periods if p in m5]
    mismatch = sum(1 for p, m in zip(periods, mains)
                   if p in m5 and tuple(m[:3]) != m5[p])
    # 连续整组重号(三位全同) & pos3 lag-1 重号率
    full_rep = int((mains[1:] == mains[:-1]).all(axis=1).sum())
    pos3 = mains[:, 2]
    rep_rate_full = float((pos3[1:] == pos3[:-1]).mean())
    rep_rate_1000 = float((pos3[-N_TEST:][1:] == pos3[-N_TEST:][:-1]).mean())
    return {"pl3_duplicate_periods": dup,
            "pl3_pl5_shared_periods": len(shared),
            "pl3_pl5_first3_mismatch": mismatch,
            "pl3_consecutive_full_repeat": full_rep,
            "expected_full_repeat": round(len(mains) / 1000.0, 2),
            "pos3_lag1_same_rate_full": round(rep_rate_full, 5),
            "pos3_lag1_same_rate_last1000": round(rep_rate_1000, 5),
            "expected_lag1_same_rate": 0.1}


def analyze_position(seq: np.ndarray, ts: list, label: str,
                     rng: np.random.Generator, full_suite: bool) -> dict:
    last = seq[-N_TEST:]
    out = {"label": label,
           "gof_full": chi2_gof(seq), "gof_last1000": chi2_gof(last),
           "homogeneity_full_240": block_homogeneity(seq),
           "homogeneity_last2000_240": block_homogeneity(seq[-2000:]),
           "transition_chi2_last1000": [lag_transition_chi2(last, L) for L in LAGS],
           "autocorr_last1000": [indicator_autocorr(last, L) for L in LAGS]}
    if full_suite:
        out["cusum_full"] = cusum_test(seq, rng)
        out["cusum_last1000"] = cusum_test(last, rng)
        out["transition_chi2_train6622"] = [lag_transition_chi2(seq[:-N_TEST], L)
                                            for L in LAGS]
        out["dow_full"] = dow_chi2(seq, ts)
        out["dow_last1000"] = dow_chi2(last, ts[-N_TEST:])
        out["simple_predictor_last1000"] = simple_predictor_auc(seq, rng)
    return out


def main():
    rng = np.random.default_rng(SEED)
    p3, m3, t3 = load("pl3_history.json")
    p5, m5, t5 = load("pl5_history.json")
    pf, mf, tf = load("3d_history.json")
    print(f"[loaded] pl3={len(p3)} pl5={len(p5)} fc3d={len(pf)}")
    print(f"[pl3 test window] periods {p3[-N_TEST]} .. {p3[-1]}")

    results = {"integrity": integrity(p3, m3, p5, m5)}
    print(json.dumps(results["integrity"], indent=1))

    results["pl3_pos3"] = analyze_position(m3[:, 2], t3, "pl3_pos3", rng, True)
    results["fc3d_pos3"] = analyze_position(mf[:, 2], tf, "fc3d_pos3", rng, True)
    results["pl5_pos3"] = analyze_position(m5[:, 2], t5, "pl5_pos3", rng, False)
    # 内部对照: pl3 pos1/pos2(ML 上 ~null)
    results["pl3_pos1"] = analyze_position(m3[:, 0], t3, "pl3_pos1", rng, False)
    results["pl3_pos2"] = analyze_position(m3[:, 1], t3, "pl3_pos2", rng, False)

    # 跨位 lag-1 依赖: pos3_t vs (pos1/pos2/pos3)_{t-1}, 最后1000期 + 训练段
    cross = {}
    for win, sl in (("last1000", slice(-N_TEST, None)), ("train", slice(None, -N_TEST))):
        sub = m3[sl]
        for src in range(3):
            cross[f"{win}_pos3_vs_pos{src + 1}_lag1"] = cross_lag_chi2(
                sub[:, 2], sub[:, src], 1)
    results["pl3_cross_lag"] = cross

    results["effect_size_calibration"] = effect_size_calibration(rng)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in results.items() if k != "integrity"},
                     ensure_ascii=False, indent=1))
    print(f"[saved] {OUT_PATH}")


if __name__ == "__main__":
    main()
