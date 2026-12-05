"""Stage124 测试 A/C 实现 — 18 期实线 (dataset.json).

组级 null 纪律: 同一期内所有线/配置/事件共享同一次开奖,
故 MC 逐期模拟整次 20/80 开奖后给全部统计量计分, 不做独立卷积.
"""
import math

import numpy as np

from offset_common import (
    DELTAS, LINES, MC_ROUNDS, N_TOTAL, hyper_moments, mc_p_two_sided,
    normal_p_two_sided, offset_set, prob_miss_but_neighbor,
    simulate_membership,
)


def build_line_configs(periods):
    """每条线取其 pick5 存在的期; 偏移集 = {n±d}\\pick5 自身."""
    configs = {}
    for line in LINES:
        items = []
        for row in periods:
            pick5 = row.get(f"line_{line}_pick5")
            if not pick5:
                continue
            sets = {d: offset_set(pick5, d, exclude=pick5) for d in DELTAS}
            items.append({"row": row, "pick5": pick5, "sets": sets})
        configs[line] = items
    return configs


def _c_event_count_null(memb, pick5):
    """MC null: 每个本位号的 '本位未中但±1中' 事件计数 (同期 5 号共享开奖)."""
    total = np.zeros(memb.shape[0], dtype=np.int64)
    for n in pick5:
        nbr_cols = [m - 1 for m in (n - 1, n + 1) if 1 <= m <= N_TOTAL]
        total += ((~memb[:, n - 1]) & memb[:, nbr_cols].any(axis=1)).astype(np.int64)
    return total


def mc_dataset_nulls(configs, rng):
    """逐期模拟整次开奖, 同一份模拟开奖给所有 (线, ±d) 偏移集与测试 C 计分."""
    by_period = {}
    for line, items in configs.items():
        for it in items:
            by_period.setdefault(it["row"]["period"], []).append((line, it))
    null_a = {(l, d): np.zeros(MC_ROUNDS, np.int64) for l in LINES for d in DELTAS}
    null_c = {l: np.zeros(MC_ROUNDS, np.int64) for l in LINES}
    for period in sorted(by_period):
        memb = simulate_membership(rng, MC_ROUNDS)
        for line, it in by_period[period]:
            for d in DELTAS:
                cols = [n - 1 for n in it["sets"][d]]
                null_a[(line, d)] += memb[:, cols].sum(axis=1)
            null_c[line] += _c_event_count_null(memb, it["pick5"])
    return null_a, null_c


def run_test_a(configs, null_a):
    """偏移集汇总命中 vs 超几何期望: 解析 summed z + 整开奖 MC 双侧 p."""
    out = {}
    for line, items in configs.items():
        for d in DELTAS:
            obs, exp, var, k_list = 0, 0.0, 0.0, []
            for it in items:
                s = it["sets"][d]
                actual = set(it["row"]["actual"])
                obs += len(actual.intersection(s))
                e, v = hyper_moments(len(s))
                exp, var = exp + e, var + v
                k_list.append(len(s))
            z = (obs - exp) / math.sqrt(var)
            null = null_a[(line, d)]
            out[f"{line}_pm{d}"] = {
                "line": line, "delta": d, "n_periods": len(items),
                "offset_set_sizes": k_list, "observed_hits": obs,
                "expected_hits": round(exp, 4), "variance": round(var, 4),
                "summed_z": round(z, 4),
                "p_normal_two_sided": round(normal_p_two_sided(z), 6),
                "p_mc_two_sided": round(mc_p_two_sided(null, obs), 6),
                "mc_null_mean": round(float(null.mean()), 4),
                "mc_null_std": round(float(null.std()), 4),
            }
    return out


def run_test_c(configs, null_c):
    """错觉量化: '本位未中但±1中' 观测频率 vs 精确无条件期望 (MC z/p)."""
    per_line, pooled_obs, pooled_exp, pooled_slots = {}, 0, 0.0, 0
    pooled_null = np.zeros(MC_ROUNDS, np.int64)
    for line, items in configs.items():
        obs, exp, slots = 0, 0.0, 0
        for it in items:
            actual = set(it["row"]["actual"])
            for n in it["pick5"]:
                slots += 1
                exp += prob_miss_but_neighbor(n)
                nbrs = [m for m in (n - 1, n + 1) if 1 <= m <= N_TOTAL]
                if n not in actual and any(m in actual for m in nbrs):
                    obs += 1
        per_line[line] = _c_entry(line, len(items), slots, obs, exp, null_c[line])
        pooled_obs += obs
        pooled_exp += exp
        pooled_slots += slots
        pooled_null += null_c[line]
    per_line["all_lines_pooled"] = _c_entry(
        "all_lines_pooled", sum(len(v) for v in configs.values()),
        pooled_slots, pooled_obs, pooled_exp, pooled_null)
    return per_line


def _c_entry(line, n_periods, slots, obs, exp, null):
    std = float(null.std())
    z = (obs - exp) / std
    return {
        "line": line, "n_periods": n_periods, "n_pick5_slots": slots,
        "observed_events": obs, "observed_freq": round(obs / slots, 4),
        "expected_events_exact": round(exp, 4),
        "expected_freq_exact": round(exp / slots, 4),
        "z_mc": round(z, 4), "p_mc_two_sided": round(mc_p_two_sided(null, obs), 6),
        "mc_null_mean": round(float(null.mean()), 4), "mc_null_std": round(std, 4),
    }
