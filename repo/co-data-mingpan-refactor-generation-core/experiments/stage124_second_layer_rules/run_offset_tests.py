"""Stage124 主入口: 检验第二层规则核心信念 "本位号 ±1/±2 容易兑现".

A. 18 期实线 (residual/fusion/mingpan/data 四线 pick5) 偏移集命中 vs 超几何期望.
B. 全史高功效: 锚 = 上期开奖 20 号, 偏移集 {n±d}\\上期号, summed z.
C. 错觉量化: 单号 ±1 兑现的无条件概率 (~44%) 与 "本位未中但±1中" 观测 vs 期望.

运行: PYTHONPATH=src python experiments/stage124_second_layer_rules/run_offset_tests.py
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

import json
from datetime import datetime, timezone

import numpy as np

from offset_common import (
    ALPHA, MC_ROUNDS, RESULTS_PATH, SEED, direction_of, load_dataset_periods,
    load_history_ascending, prob_at_least_one_neighbor, prob_miss_but_neighbor,
)
from tests_dataset import build_line_configs, mc_dataset_nulls, run_test_a, run_test_c
from tests_history import run_test_b


def _findings_test_a(test_a):
    out = []
    for key, r in test_a.items():
        z, p = r["summed_z"], r["p_mc_two_sided"]
        out.append({
            "name": f"A_{key}", "z": z, "p": p, "direction": direction_of(z, p),
            "summary": (
                f"18期实线 {r['line']} pick5 ±{r['delta']} 偏移集 "
                f"({r['n_periods']}期): 命中 {r['observed_hits']} vs 超几何期望 "
                f"{r['expected_hits']}, summed z={z}, MC p={p}"),
        })
    return out


def _findings_test_b(test_b):
    out = []
    for key, r in test_b.items():
        z, p = r["summed_z"], r["p_mc_two_sided"]
        out.append({
            "name": f"B_{key}", "z": z, "p": p, "direction": direction_of(z, p),
            "summary": (
                f"全史 {r['n_periods']} 期, 锚=上期开奖20号, ±{r['delta']} 偏移集"
                f"(均值 {r['offset_set_size_mean']} 号): 命中 {r['observed_hits']} "
                f"vs 期望 {r['expected_hits']}, summed z={z}, MC p={p}"),
        })
    return out


def _findings_test_c(test_c, p_one_neighbor):
    out = []
    for key, r in test_c.items():
        z, p = r["z_mc"], r["p_mc_two_sided"]
        out.append({
            "name": f"C_miss_but_neighbor_{key}", "z": z, "p": p,
            "direction": direction_of(z, p),
            "summary": (
                f"{key}: '本位未中但±1中' 观测 {r['observed_events']}/"
                f"{r['n_pick5_slots']} ({r['observed_freq']:.1%}) vs 无条件精确期望 "
                f"{r['expected_freq_exact']:.1%}; 单号±1至少一开出的无条件概率即达 "
                f"{p_one_neighbor:.1%}, '09→10兑现' 类叙事在 iid 下本就高频"),
        })
    return out


def build_findings(test_a, test_b, test_c):
    findings = _findings_test_a(test_a) + _findings_test_b(test_b)
    findings += _findings_test_c(test_c, prob_at_least_one_neighbor(40))
    return findings


def _print_summary(results):
    print("=" * 78)
    for section in ("test_A_18period_lines", "test_B_full_history", "test_C_illusion"):
        print(f"[{section}]")
        block = results[section]
        rows = block.get("per_line", block) if section == "test_C_illusion" else block
        for key, r in rows.items():
            if not isinstance(r, dict):
                continue
            z = r.get("summed_z", r.get("z_mc"))
            obs = r.get("observed_hits", r.get("observed_events"))
            exp = r.get("expected_hits", r.get("expected_events_exact"))
            print(f"  {key:28s} n={r['n_periods']:>4} obs={obs:>6} exp={exp:>9} "
                  f"z={z:>7} p_mc={r['p_mc_two_sided']}")
    print("=" * 78)


def main():
    rng = np.random.default_rng(SEED)
    periods = load_dataset_periods()
    history = load_history_ascending()
    configs = build_line_configs(periods)

    null_a, null_c = mc_dataset_nulls(configs, rng)
    test_a = run_test_a(configs, null_a)
    test_c = run_test_c(configs, null_c)
    test_b = run_test_b(history, rng)

    results = {
        "stage": "stage124_second_layer_rules_offset",
        "belief_under_test": "本位号 ±1/±2 容易兑现",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "seed": SEED, "mc_rounds": MC_ROUNDS, "alpha_two_sided": ALPHA,
            "null_model": "iid Hypergeom(80,20,k); 组级 null 逐期模拟整次 20/80 开奖",
            "dataset_periods": len(periods),
            "history_periods": len(history),
            "history_span": [history[0]["period"], history[-1]["period"]],
        },
        "test_A_18period_lines": test_a,
        "test_B_full_history": test_b,
        "test_C_illusion": {
            "p_at_least_one_neighbor_interior_exact": prob_at_least_one_neighbor(40),
            "p_at_least_one_neighbor_edge_exact": prob_at_least_one_neighbor(1),
            "p_miss_but_neighbor_interior_exact": prob_miss_but_neighbor(40),
            "p_miss_but_neighbor_edge_exact": prob_miss_but_neighbor(1),
            "per_line": test_c,
        },
    }
    results["findings"] = build_findings(test_a, test_b, test_c)
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_summary(results)
    print(f"written: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
