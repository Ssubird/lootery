"""镜头: 数据完整性 — pl3_history.json 期号/时间戳/缺重/乱序 + pos3 序列结构体检。

真实跑, 不伪造。输出全部为实测值。
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone

import numpy as np
from scipy import stats

PL3 = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery/pl3_history.json"
N_TEST = 1000
MC_SIMS = 2000
RNG = np.random.default_rng(20260610)


def load(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    rows = list(reversed(raw))  # 升序
    return rows


def check_periods(rows):
    periods = [r["period"] for r in rows]
    dup = [p for p, c in Counter(periods).items() if c > 1]
    asc_ok = all(periods[i] < periods[i + 1] for i in range(len(periods) - 1))
    # 按年统计 + 年内连续性
    per_year = {}
    gaps = []
    for p in periods:
        y, no = int(p[:4]), int(p[4:])
        per_year.setdefault(y, []).append(no)
    year_summary = {}
    for y, nos in sorted(per_year.items()):
        nos_sorted = sorted(nos)
        expected = set(range(nos_sorted[0], nos_sorted[-1] + 1))
        missing = sorted(expected - set(nos_sorted))
        year_summary[y] = {
            "count": len(nos), "min": nos_sorted[0], "max": nos_sorted[-1],
            "missing_in_range": missing[:20], "n_missing": len(missing),
        }
        for m in missing:
            gaps.append(f"{y}{m:03d}")
    return {"n_rows": len(rows), "n_duplicate_periods": len(dup),
            "duplicates": dup[:10], "ascending_ok": asc_ok,
            "per_year": year_summary, "all_gap_periods": gaps}


def check_timestamps(rows):
    out = {"period_year_mismatch": [], "nonmono": 0, "gap_gt3d": []}
    prev = None
    deltas = Counter()
    for r in rows:
        ts = datetime.fromisoformat(r["timestamp"])
        py = int(r["period"][:4])
        if ts.year != py:
            out["period_year_mismatch"].append((r["period"], r["timestamp"]))
        if prev is not None:
            d = (ts - prev).days
            deltas[d] += 1
            if d <= 0:
                out["nonmono"] += 1
            if d > 3:
                out["gap_gt3d"].append((r["period"], d))
        prev = ts
    out["delta_days_hist"] = dict(sorted(deltas.items()))
    out["period_year_mismatch"] = out["period_year_mismatch"][:10]
    out["gap_gt3d"] = out["gap_gt3d"][:20]
    return out


def longest_run(seq):
    best, cur = 1, 1
    for i in range(1, len(seq)):
        cur = cur + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, cur)
    return best


def mc_longest_run(n, sims=MC_SIMS):
    runs = [longest_run(RNG.integers(0, 10, n)) for _ in range(sims)]
    return np.array(runs)


def pos3_structure(rows):
    pos3 = np.array([r["main"][2] for r in rows])
    n = len(pos3)
    res = {}
    for name, seq in [("full", pos3), ("last1000", pos3[-N_TEST:])]:
        lr = longest_run(seq)
        null = mc_longest_run(len(seq))
        res[f"{name}_longest_run"] = {
            "observed": int(lr), "mc_mean": round(float(null.mean()), 3),
            "mc_p_ge": round(float((null >= lr).mean()), 4)}
        cnt = np.bincount(seq, minlength=10)
        chi2, p = stats.chisquare(cnt)
        res[f"{name}_digit_chi2_uniform"] = {
            "counts": cnt.tolist(), "chi2": round(float(chi2), 3), "p": round(float(p), 5)}
    # 时代突变: 7 块 ~1089 期, 块间 chi2 同质性
    blocks = np.array_split(pos3, 7)
    table = np.array([np.bincount(b, minlength=10) for b in blocks])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    res["era_homogeneity_7blocks"] = {"chi2": round(float(chi2), 2),
                                      "dof": int(dof), "p": round(float(p), 5),
                                      "block_counts": table.tolist()}
    # 周期性: lag1..10 转移 chi2 (last1000)
    w = pos3[-N_TEST:]
    lag_p = {}
    for lag in range(1, 11):
        tab = np.zeros((10, 10), int)
        for a, b in zip(w[:-lag], w[lag:]):
            tab[a, b] += 1
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        lag_p[lag] = round(float(p), 5)
    res["last1000_lag_transition_chi2_p"] = lag_p
    # dow × pos3 (last1000) — 模型有 dow 特征
    ts = [datetime.fromisoformat(r["timestamp"]) for r in rows[-N_TEST:]]
    dow = np.array([t.weekday() for t in ts])
    tab = np.zeros((7, 10), int)
    for d, v in zip(dow, w):
        tab[d, v] += 1
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    res["last1000_dow_x_pos3"] = {"chi2": round(float(chi2), 2), "dof": int(dof),
                                  "p": round(float(p), 5)}
    # 整行重复: 连续两期 main 完全相同的次数 (期望 n/1000)
    mains = np.array([r["main"] for r in rows])
    same_next = int((mains[1:] == mains[:-1]).all(axis=1).sum())
    res["consecutive_identical_full_draw"] = {
        "count": same_next, "expected_iid": round((n - 1) / 1000.0, 2)}
    return res


def main():
    rows = load(PL3)
    out = {
        "periods": check_periods(rows),
        "timestamps": check_timestamps(rows),
        "pos3": pos3_structure(rows),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
