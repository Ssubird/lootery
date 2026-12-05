"""Stage122: 守多注结构终身仿真 — distinct vs bundle vs hybrid.

预注册设计 (见 workflow wf_8cb03263-503):
视野 10/30/50 年 × 150 期/年; K∈{1,3,5,16} 注/期; 结构 distinct(K红组×1蓝) /
bundle(1红组×K蓝) / hybrid(4×4, 仅K=16); 冷号因子保守/乐观双轨。
事件模型: 每红组每期 P(6红全中)=1/C(33,6); 蓝球均匀 1/16; 奖金查
prize_model.json (同奖人数 = 你的注数 + Poisson(λ_cold))。
不变量: 同 K 下三结构 P(≥1头奖) 必须相等 (=1-exp(-K×期数/17,721,088))。
排除三等及以下小奖 (对'百万+事件'指标无影响, E[net] 略偏保守, 已披露)。
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PM = json.load(open(os.path.join(HERE, "prize_model.json"), encoding="utf-8"))
OUT = os.path.join(HERE, "structure_results.json")
P_RED = 1.0 / math.comb(33, 6)         # 6红全中概率 = 1/1,107,568
N_PATHS = 200000
SEED = 122
HORIZON_YEARS = [10, 30, 50]
DRAWS_PER_YEAR = 150
TICKET = 2.0
# (K, 结构名, 红组数 g, 每组蓝数 b)
CELLS = [(1, "single", 1, 1),
         (3, "distinct", 3, 1), (3, "bundle", 1, 3),
         (5, "distinct", 5, 1), (5, "bundle", 1, 5),
         (16, "distinct", 16, 1), (16, "bundle", 1, 16), (16, "hybrid", 4, 4)]
TRACKS = {"conservative": (PM["cold_factor"]["lambda1_cold"]["conservative"],
                           PM["cold_factor"]["lambda2_cold"]["conservative"]),
          "optimistic": (PM["cold_factor"]["lambda1_cold"]["optimistic"],
                         PM["cold_factor"]["lambda2_cold"]["optimistic"])}
# 一等奖单注中位奖金 grid (现代期), >20 人按幂律外推 (近似, 冷号下 n1>20 极罕见)
P1_N = np.array([1, 2, 3, 5, 10, 20], dtype=float)
P1_V = np.array([1e7, 1e7, 1e7, 8829188, 6875089, 5762864])
POT2_MEDIAN = PM["prize2_by_n2"]["formula_recent2y"]["pot2_median"]   # 25.3M
POT2_LOGSD = 0.26   # pot2/sales cv≈0.268 → lognormal 近似


def prize1_lookup(n1_tot: np.ndarray) -> np.ndarray:
    v = np.interp(n1_tot, P1_N, P1_V)
    big = n1_tot > 20
    v[big] = P1_V[-1] * (20.0 / n1_tot[big]) ** 0.8
    return v


def simulate_cell(K, g, b, draws, lam1c, lam2c, rng) -> dict:
    """稀疏事件采样: 先采每条人生路径的红中事件数, 再展开事件."""
    lam_ev = g * draws * P_RED
    n_ev = rng.poisson(lam_ev, N_PATHS)
    M = int(n_ev.sum())
    path_id = np.repeat(np.arange(N_PATHS), n_ev)
    # 每事件: 蓝球是否命中 (b/16), 头奖同奖人数, 二等奖同奖人数, 二等奖池
    blue_hit = rng.random(M) < (b / 16.0)
    n1_tot = 1.0 + rng.poisson(lam1c, M)
    p1 = prize1_lookup(n1_tot) * blue_hit
    sec_cnt = b - blue_hit.astype(int)                  # 你的二等奖注数
    n2_tot = sec_cnt + rng.poisson(lam2c, M)
    pot2 = POT2_MEDIAN * np.exp(rng.normal(0.0, POT2_LOGSD, M))
    p2_each = np.where(n2_tot > 0, pot2 / np.maximum(n2_tot, 1), 0.0)
    haul = p1 + sec_cnt * p2_each                       # 单事件总进账
    # 聚合到路径
    any_jack = np.zeros(N_PATHS, dtype=bool)
    np.logical_or.at(any_jack, path_id, blue_hit)
    max_haul = np.zeros(N_PATHS)
    np.maximum.at(max_haul, path_id, haul)
    tot_win = np.bincount(path_id, weights=haul, minlength=N_PATHS)
    spend = K * TICKET * draws
    return {
        "P_jackpot": round(float(any_jack.mean()), 6),
        "P_jackpot_analytic": round(1 - math.exp(-K * draws / (math.comb(33, 6) * 16.0)), 6),
        "P_event_ge_1M": round(float((max_haul >= 1e6).mean()), 6),
        "P_event_ge_5M": round(float((max_haul >= 5e6).mean()), 6),
        "E_max_event": round(float(max_haul.mean()), 1),
        "E_total_win": round(float(tot_win.mean()), 1),
        "spend": spend,
        "E_net": round(float(tot_win.mean()) - spend, 1),
        "mean_events": round(float(n_ev.mean()), 5),
    }


def main():
    results = {"design": {"n_paths": N_PATHS, "seed": SEED, "ticket": TICKET,
                          "draws_per_year": DRAWS_PER_YEAR, "p_red": P_RED,
                          "excluded": "三等及以下小奖 (E_net 偏保守 ~票面30%返还未计)"},
               "cells": [], "invariant_check": {"passed": True, "details": []}}
    rng = np.random.default_rng(SEED)
    for years in HORIZON_YEARS:
        draws = years * DRAWS_PER_YEAR
        for track, (l1, l2) in TRACKS.items():
            for K, name, g, b in CELLS:
                m = simulate_cell(K, g, b, draws, l1, l2, rng)
                results["cells"].append({"years": years, "K": K, "structure": name,
                                         "g": g, "b": b, "track": track, **m})
        # 不变量: 同 K 同视野下各结构 P_jackpot 与解析值一致 (3σ MC 误差内)
        for K in {c[0] for c in CELLS}:
            sub = [c for c in results["cells"]
                   if c["years"] == years and c["K"] == K and c["track"] == "conservative"]
            ana = sub[0]["P_jackpot_analytic"]
            se = math.sqrt(ana * (1 - ana) / N_PATHS)
            for c in sub:
                ok = abs(c["P_jackpot"] - ana) <= max(3 * se, 1e-6)
                results["invariant_check"]["details"].append(
                    {"years": years, "K": K, "structure": c["structure"],
                     "mc": c["P_jackpot"], "analytic": ana, "ok": bool(ok)})
                if not ok:
                    results["invariant_check"]["passed"] = False
    json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("invariant passed:", results["invariant_check"]["passed"])
    print(f"{'年':<4}{'K':<4}{'结构':<10}{'轨':<14}{'P(头奖)':>10}{'P(≥100万)':>12}{'P(≥500万)':>12}{'E[max事件]':>12}{'净期望':>12}")
    for c in results["cells"]:
        print(f"{c['years']:<4}{c['K']:<4}{c['structure']:<10}{c['track']:<14}"
              f"{c['P_jackpot']:>10.5f}{c['P_event_ge_1M']:>12.5f}{c['P_event_ge_5M']:>12.5f}"
              f"{c['E_max_event']:>12.0f}{c['E_net']:>12.0f}")
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
