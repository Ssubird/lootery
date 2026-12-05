"""Stage124 测试 B 实现 — 全史高功效版.

锚集 = 上一期开奖 20 号, 偏移集 = {n±d}∩[1,80] \\ 上期号, 期望逐期按 |S| 计算.
MC null: 把 [1,80] 按 (S1\\S2, S2\\S1, S1∩S2, 其余) 固定分块,
整次 20/80 开奖在该分块上的开出数精确服从多元超几何 (无损边际),
±1/±2 两个配置共享同一次模拟开奖 — 等价于逐期模拟整次开奖后给两套集合计分.
"""
import math

import numpy as np

from offset_common import (
    DELTAS, MC_ROUNDS, N_DRAWN, N_TOTAL, hyper_moments, mc_p_two_sided,
    normal_p_two_sided, offset_set,
)


def _partition_cells(s1, s2):
    set1, set2 = set(s1), set(s2)
    a = len(set1 - set2)
    b = len(set2 - set1)
    c = len(set1 & set2)
    return a, b, c, N_TOTAL - a - b - c


def collect_history_pairs(history):
    """相邻期对: (上期 20 号 → 偏移集, 当期开奖)."""
    pairs = []
    for prev, cur in zip(history[:-1], history[1:]):
        anchors = prev["numbers"]
        s1 = offset_set(anchors, 1, exclude=anchors)
        s2 = offset_set(anchors, 2, exclude=anchors)
        pairs.append({
            "target_period": cur["period"], "actual": set(cur["numbers"]),
            "sets": {1: s1, 2: s2}, "cells": _partition_cells(s1, s2),
        })
    return pairs


def _mc_history_nulls(pairs, rng):
    null = {1: np.zeros(MC_ROUNDS, np.int64), 2: np.zeros(MC_ROUNDS, np.int64)}
    for pair in pairs:
        colors = list(pair["cells"])
        cnt = rng.multivariate_hypergeometric(
            colors, N_DRAWN, size=MC_ROUNDS, method="count")
        null[1] += cnt[:, 0] + cnt[:, 2]
        null[2] += cnt[:, 1] + cnt[:, 2]
    return null


def run_test_b(history, rng):
    pairs = collect_history_pairs(history)
    null = _mc_history_nulls(pairs, rng)
    out = {}
    for d in DELTAS:
        obs, exp, var, k_sum, k_min, k_max = 0, 0.0, 0.0, 0, N_TOTAL, 0
        for pair in pairs:
            s = pair["sets"][d]
            obs += len(pair["actual"].intersection(s))
            e, v = hyper_moments(len(s))
            exp, var = exp + e, var + v
            k_sum += len(s)
            k_min, k_max = min(k_min, len(s)), max(k_max, len(s))
        z = (obs - exp) / math.sqrt(var)
        out[f"prev_draw_pm{d}"] = {
            "anchor": "previous_draw_20_numbers", "delta": d,
            "n_periods": len(pairs),
            "offset_set_size_mean": round(k_sum / len(pairs), 4),
            "offset_set_size_min": k_min, "offset_set_size_max": k_max,
            "observed_hits": obs, "expected_hits": round(exp, 4),
            "variance": round(var, 4), "summed_z": round(z, 4),
            "p_normal_two_sided": round(normal_p_two_sided(z), 6),
            "p_mc_two_sided": round(mc_p_two_sided(null[d], obs), 6),
            "mc_null_mean": round(float(null[d].mean()), 4),
            "mc_null_std": round(float(null[d].std()), 4),
        }
    return out
