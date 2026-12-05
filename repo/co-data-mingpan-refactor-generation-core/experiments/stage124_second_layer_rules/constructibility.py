"""Stage124: 量化"事后全中注"的可构造性.

问题: 用户每天屏幕上"看得到"的候选号池, 事后能否拼出 6 码全中注?
若随机圈同样多的号也能做到, 则"差点买到"是事后视角错觉.
null: 每期开奖为 20/80 超几何; 组级 null 按期模拟整次开奖共享给所有票.
"""
import json
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(r"F:/桌面/彩票预测/co-llm/experiments")
DATASET_PATH = BASE / "stage123_retrospective_fusion" / "dataset.json"
INPUTS_PATH = BASE / "stage124_second_layer_rules" / "inputs.json"
OUT_PATH = BASE / "stage124_second_layer_rules" / "constructibility_results.json"

N_BALLS, N_DRAWN, FULL_HIT_K = 80, 20, 6
MC_ROUNDS, MC_SEED, MC_CHUNK = 100_000, 123, 20_000
LINES = ("mingpan", "data", "fusion", "residual")
VARIANTS = ("A_pool12_only", "B_plus_stage52", "C_plus_stage109", "D_full_with_halo")
COMB6 = np.array([comb(c, FULL_HIT_K) for c in range(N_DRAWN + 1)], dtype=np.int64)


def build_pools(rec):
    """四个嵌套配置: 四线pool12 → +stage52主推 → +stage109票号 → +pick5 ±1 halo.

    residual 线在前 7 期不存在(当时屏幕上也没有), 按实际存在的线构池."""
    pool_a = set()
    for ln in LINES:
        pool_a |= set(rec.get(f"line_{ln}_pool12") or [])
    pool_b = pool_a | set(rec["stage52_main_union"])
    pool_c = pool_b | set(rec.get("stage109_primary_union") or [])
    pool_c |= set(rec.get("stage109_optional_union") or [])
    halo = set()
    for ln in LINES:
        for n in rec.get(f"line_{ln}_pick5") or []:
            halo |= {x for x in (n - 1, n, n + 1) if 1 <= x <= N_BALLS}
    pool_d = pool_c | halo
    return dict(zip(VARIANTS, (sorted(pool_a), sorted(pool_b), sorted(pool_c), sorted(pool_d))))


def hyper_moments(k):
    """超几何 H(80,20,k): E=k/4, Var=k*(20/80)*(60/80)*(80-k)/79."""
    p = N_DRAWN / N_BALLS
    return k * p, k * p * (1 - p) * (N_BALLS - k) / (N_BALLS - 1)


def simulate_null(period_pools):
    """组级 null: 每轮每期独立模拟整次 20/80 开奖, 同一次开奖给该期全部配置计分."""
    rng = np.random.default_rng(MC_SEED)
    n_periods = len(period_pools)
    cov = {v: np.zeros((MC_ROUNDS, n_periods), dtype=np.int8) for v in VARIANTS}
    for pi, pools in enumerate(period_pools):
        idx = {v: np.array(pools[v], dtype=np.int64) - 1 for v in VARIANTS}
        done = 0
        while done < MC_ROUNDS:
            c = min(MC_CHUNK, MC_ROUNDS - done)
            vals = rng.random((c, N_BALLS))
            thr = np.partition(vals, N_DRAWN - 1, axis=1)[:, N_DRAWN - 1]
            for v in VARIANTS:
                hit = vals[:, idx[v]] <= thr[:, None]
                cov[v][done:done + c, pi] = hit.sum(axis=1)
            done += c
    return cov


def mc_pvalue(null_samples, observed):
    """单侧 p: P(null >= observed), +1 平滑."""
    return float(((null_samples >= observed).sum() + 1) / (len(null_samples) + 1))


def variant_stats(name, pools_by_period, coverages, null_cov):
    """单配置统计: 解析 summed z + MC 经验 p (sum覆盖/可构造期数/全中注组合数)."""
    sizes = [len(p[name]) for p in pools_by_period]
    covs = np.array([c[name] for c in coverages])
    e_sum, var_sum = 0.0, 0.0
    for k in sizes:
        e, v = hyper_moments(k)
        e_sum, var_sum = e_sum + e, var_sum + v
    z_sum = float((covs.sum() - e_sum) / sqrt(var_sum))
    null = null_cov[name]
    null_sum = null.sum(axis=1, dtype=np.int64)
    null_nconstr = (null >= FULL_HIT_K).sum(axis=1)
    null_combos = COMB6[null].sum(axis=1)
    obs_nconstr = int((covs >= FULL_HIT_K).sum())
    obs_combos = int(COMB6[covs].sum())
    return {
        "variant": name,
        "pool_sizes": sizes,
        "median_pool_size": float(np.median(sizes)),
        "coverages": covs.tolist(),
        "sum_coverage_observed": int(covs.sum()),
        "sum_coverage_expected_hypergeom": round(e_sum, 3),
        "summed_z_analytic": round(z_sum, 4),
        "mc_p_sum_coverage": mc_pvalue(null_sum, covs.sum()),
        "mc_null_sum_coverage_mean": round(float(null_sum.mean()), 3),
        "mc_null_sum_coverage_std": round(float(null_sum.std()), 3),
        "n_full_hit_constructible_observed": obs_nconstr,
        "mc_p_n_constructible": mc_pvalue(null_nconstr, obs_nconstr),
        "mc_null_n_constructible_mean": round(float(null_nconstr.mean()), 3),
        "mc_null_n_constructible_std": round(float(null_nconstr.std()), 3),
        "total_full_hit_combos_observed": obs_combos,
        "median_full_hit_combos": float(np.median(COMB6[covs])),
        "mc_p_total_combos": mc_pvalue(null_combos, obs_combos),
        "mc_null_total_combos_mean": round(float(null_combos.mean()), 3),
        "mc_null_total_combos_std": round(float(null_combos.std()), 3),
        "per_period_full_hit_combos": COMB6[covs].tolist(),
    }


def check_hindsight_claims(claims, period_map, pools_map):
    """逐张确认 6 张'事后全中票': 是否全落在当期可见池(D配置)内, 以及对 history actual 的真实命中."""
    rows = []
    for entry in claims:
        period = str(entry["period"])
        rec = period_map.get(period)
        for ticket in entry["tickets"]:
            tset = set(ticket)
            actual = set(rec["actual"]) if rec else set()
            pool = set(pools_map[period]["D_full_with_halo"]) if rec else set()
            rows.append({
                "period": period,
                "ticket": sorted(ticket),
                "all_in_visible_pool": bool(tset <= pool),
                "missing_from_pool": sorted(tset - pool),
                "hits_vs_history_actual": len(tset & actual),
                "is_real_full_hit": bool(tset <= actual),
            })
    return rows


def main():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    inputs = json.loads(INPUTS_PATH.read_text(encoding="utf-8"))
    periods = dataset["periods"]
    pools_by_period = [build_pools(rec) for rec in periods]
    coverages = [
        {v: len(set(pools[v]) & set(rec["actual"])) for v in VARIANTS}
        for rec, pools in zip(periods, pools_by_period)
    ]
    null_cov = simulate_null(pools_by_period)
    variants = [variant_stats(v, pools_by_period, coverages, null_cov) for v in VARIANTS]
    period_map = {str(rec["period"]): rec for rec in periods}
    pools_map = {str(rec["period"]): p for rec, p in zip(periods, pools_by_period)}
    claims = check_hindsight_claims(inputs["gpt_hindsight_full_hit_claims"], period_map, pools_map)
    per_period = [
        {
            "period": str(rec["period"]),
            "pool_size_full": len(pools["D_full_with_halo"]),
            "coverage_full": cov["D_full_with_halo"],
            "full_hit_constructible": cov["D_full_with_halo"] >= FULL_HIT_K,
            "n_full_hit_combos": int(COMB6[cov["D_full_with_halo"]]),
            "coverage_by_variant": cov,
            "has_stage109": "stage109_primary_union" in rec,
        }
        for rec, pools, cov in zip(periods, pools_by_period, coverages)
    ]
    full = next(v for v in variants if v["variant"] == "D_full_with_halo")
    result = {
        "stage": "stage124_constructibility",
        "question": "事后全中注可构造 ≠ 事前可预测; 检验可见池覆盖力是否超过随机同尺寸池",
        "null_model": "每期 20/80 超几何整次开奖, 组级共享; MC seed=123, rounds=100000",
        "n_periods": len(periods),
        "per_period": per_period,
        "variants": variants,
        "hindsight_claim_checks": claims,
        "summary": build_summary(full, claims, len(periods)),
    }
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"written: {OUT_PATH}")
    for v in variants:
        print(v["variant"], "z=", v["summed_z_analytic"], "p_sum=", v["mc_p_sum_coverage"],
              "n_constructible=", v["n_full_hit_constructible_observed"],
              "p_nc=", v["mc_p_n_constructible"], "combos=", v["total_full_hit_combos_observed"],
              "p_combos=", v["mc_p_total_combos"])


def build_summary(full, claims, n_periods):
    n_in_pool = sum(c["all_in_visible_pool"] for c in claims)
    n_real_full = sum(c["is_real_full_hit"] for c in claims)
    return {
        "n_periods": n_periods,
        "n_full_hit_constructible": full["n_full_hit_constructible_observed"],
        "median_pool_size": full["median_pool_size"],
        "median_full_hit_combos": full["median_full_hit_combos"],
        "coverage_lift_z": full["summed_z_analytic"],
        "mc_p_sum_coverage": full["mc_p_sum_coverage"],
        "hindsight_claims_total": len(claims),
        "hindsight_claims_all_in_pool": n_in_pool,
        "hindsight_claims_real_full_hit_vs_history": n_real_full,
        "conclusion_zh": (
            "18/18 期都能从可见池(中位 39.5 号)事后拼出全中 6 码注(中位 56 注/期), "
            "但这是 ~40 号随机池的常态: 4 个池配置覆盖力 z 在 -0.85~+0.57 全不显著 (MC p>=0.30), "
            "可构造期数 18/18 在 null 下本就有 ~63% 概率; 且 GPT 6 张'事后全中票'仅 1 张完全落在可见池内, "
            "其余借用了池外号 — '差点就能买到'是纯事后视角错觉。"
        ),
    }


if __name__ == "__main__":
    main()
