# -*- coding: utf-8 -*-
"""Stage123 family: 用户三元直觉专测 (主推+残差+融合/实战).

四个三元组 {ABC, ABD, ACD, BCD} x 3 结合方式 {intersect, at_least_2, union} = 12 配置.
统一统计协议: 超几何 iid null + 2000 轮置换检验 (seed=123, 每配置独立 Random).
"""
import json
import math
import random
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET_PATH = "F:/桌面/彩票预测/co-llm/experiments/stage123_retrospective_fusion/dataset.json"
RESULTS_PATH = (
    "F:/桌面/彩票预测/co-llm/experiments/stage123_retrospective_fusion/"
    "family_user_triple_results.json"
)
SEED = 123
N_PERM = 2000
N_BALLS = 80
N_DRAWN = 20

SOURCES = {
    "A": "stage52_main_union",
    "B": "line_residual_pool12",
    "C": "line_fusion_pool12",
    "D": "stage109_primary_union",
}
TRIPLES = ["ABC", "ABD", "ACD", "BCD"]
COMBINE_MODES = ["intersect", "at_least_2", "union"]


def combine(sets, mode):
    """三集合按指定方式结合."""
    if mode == "intersect":
        return sets[0] & sets[1] & sets[2]
    if mode == "union":
        return sets[0] | sets[1] | sets[2]
    # at_least_2: 出现在 >=2 个来源中的号码
    counts = {}
    for s in sets:
        for n in s:
            counts[n] = counts.get(n, 0) + 1
    return {n for n, c in counts.items() if c >= 2}


def hypergeom_moments(k):
    """超几何 E/Var: 从 80 取 k, 命中 20 个开奖号."""
    p = N_DRAWN / N_BALLS
    e = k * p
    var = k * p * (1 - p) * ((N_BALLS - k) / (N_BALLS - 1))
    return e, var


def collect_picks(periods, triple, mode):
    """逐期产生 S_t; 来源缺失或 k_t=0 的期跳过, 计数如实记录."""
    picks, missing_source, empty_pick = [], 0, 0
    for rec in periods:
        sets = []
        for letter in triple:
            vals = rec.get(SOURCES[letter])
            if not vals:
                sets = None
                break
            sets.append(set(vals))
        if sets is None:
            missing_source += 1
            continue
        s = combine(sets, mode)
        if not s:
            empty_pick += 1
            continue
        picks.append((rec["period"], s, set(rec["actual"])))
    return picks, missing_source, empty_pick


def permutation_pvalue(picks, obs_total):
    """2000 轮: 每期均匀无放回抽 k_t 个号, 总命中 >= obs 的比例 (加1平滑)."""
    rng = random.Random(SEED)
    ks = [len(s) for _, s, _ in picks]
    actuals = [a for _, _, a in picks]
    count_ge = 0
    for _ in range(N_PERM):
        total = 0
        for k, actual in zip(ks, actuals):
            total += sum(1 for n in rng.sample(range(1, N_BALLS + 1), k) if n in actual)
        if total >= obs_total:
            count_ge += 1
    return (count_ge + 1) / (N_PERM + 1)


def evaluate_config(periods, triple, mode):
    picks, missing_source, empty_pick = collect_picks(periods, triple, mode)
    total_picked = sum(len(s) for _, s, _ in picks)
    total_hits = sum(len(s & a) for _, s, a in picks)
    exp_sum, var_sum = 0.0, 0.0
    for _, s, _ in picks:
        e, v = hypergeom_moments(len(s))
        exp_sum += e
        var_sum += v
    z = (total_hits - exp_sum) / math.sqrt(var_sum) if var_sum > 0 else 0.0
    p_perm = permutation_pvalue(picks, total_hits) if picks else None
    return {
        "config": f"{triple}_{mode}",
        "triple": triple,
        "mode": mode,
        "n_periods": len(picks),
        "skipped_missing_source": missing_source,
        "skipped_empty_pick": empty_pick,
        "total_picked": total_picked,
        "total_hits": total_hits,
        "expected_hits": round(exp_sum, 3),
        "z": round(z, 3),
        "p_perm": round(p_perm, 6) if p_perm is not None else None,
        "mean_pool_size": round(total_picked / len(picks), 3) if picks else 0.0,
        "per_period": [
            {"period": pid, "k": len(s), "hits": len(s & a)} for pid, s, a in picks
        ],
    }


def main():
    with open(DATASET_PATH, encoding="utf-8") as f:
        periods = json.load(f)["periods"]
    results = [
        evaluate_config(periods, triple, mode)
        for triple in TRIPLES
        for mode in COMBINE_MODES
    ]
    out = {
        "family": "user_triple_fusion",
        "protocol": {
            "null": "hypergeometric iid (80 choose 20)",
            "n_perm": N_PERM,
            "seed": SEED,
            "p_perm": "(count(perm_total>=obs)+1)/(n_perm+1)",
        },
        "sources": SOURCES,
        "results": results,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for r in results:
        print(
            f"{r['config']:<22} n={r['n_periods']:>2} picked={r['total_picked']:>4} "
            f"hits={r['total_hits']:>3} exp={r['expected_hits']:>7.3f} "
            f"z={r['z']:>7.3f} p_perm={r['p_perm']} mean_k={r['mean_pool_size']}"
        )


if __name__ == "__main__":
    main()
