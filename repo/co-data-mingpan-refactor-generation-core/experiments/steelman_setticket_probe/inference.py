"""setticket probe v2 推断层: 红队统计镜头修复后的三轨推断。

confirmatory(唯一判定轨, 预注册):
    paired_z + 重抽开奖 MC null(B=10000) —— H0='开奖与历史独立、均匀 K-子集'
    是完全已知的分布, 固定真实模型分数, 只重抽 600 期开奖, 精确 Monte-Carlo,
    保留同期票间重叠相关, 零重训成本, p 分辨率 1/(B+1)。
secondary(同为 confirmatory 的参数化对照):
    H0 下 d_t 是鞅差序列(E[d_t|F_{t-1}]=0, 跨期不相关), n=600 的自归一 t
    统计量渐近 N(0,1) → 单边正态 p。判定取两者合取(都过才算旗标, 保守)。
diagnostic(不参与判定):
    30 次标签置换 walk-forward 只用于核查 null_z mean≈0/std≈1(参数化近似成立)。
p 估计量: Phipson & Smyth (2010) 无偏 (b+1)/(B+1)。
"""

from __future__ import annotations

import math

import numpy as np

MC_B = 10_000                 # 重抽开奖次数(零重训成本)
MC_SEED = 909_090
NULL_Z_MEAN_TOL = 0.5         # 诊断告警阈: |mean| 超出则参数化近似存疑
NULL_Z_STD_RANGE = (0.6, 1.6)


def paired_stats(diffs: np.ndarray) -> tuple[float, float]:
    """逐期配对 d_t → (z, 单边正态 p)。d 退化时显式抛错(No-Silent-Fallback)。"""
    sd = diffs.std(ddof=1)
    if sd == 0:
        raise ValueError("paired diffs 标准差为 0 — 分数全平票, 协议失效")
    z = float(diffs.mean() / (sd / math.sqrt(len(diffs))))
    return z, float(0.5 * math.erfc(z / math.sqrt(2)))


def random_draw_masks(rng: np.random.Generator, cfg: tuple[int, int, int]) -> np.ndarray:
    """(B, N+1) float32 掩码, 每行均匀无放回抽 K 个号(Gumbel/argpartition 技巧)。"""
    b, n_universe, draw_k = cfg
    idx = np.argpartition(rng.random((b, n_universe)), draw_k - 1, axis=1)[:, :draw_k] + 1
    masks = np.zeros((b, n_universe + 1), dtype=np.float32)
    np.put_along_axis(masks, idx, 1.0, axis=1)
    return masks


def mc_redraw_null(pools: dict, scores: dict, real_z: float, game_cfg: tuple[int, int, int]) -> dict:
    """固定真实分数的 top-K 选择, 对每个测试期重抽 B 次开奖, 得 z* 零分布。

    pools[t]: (M, pick) 票号; scores[t]: (M,) 真实模型分; game_cfg=(N, K, top_k)。
    """
    n_universe, draw_k, top_k = game_cfg
    rng = np.random.default_rng(MC_SEED)
    periods = sorted(scores)
    d_null = np.empty((MC_B, len(periods)), dtype=np.float32)
    for j, t in enumerate(periods):
        membership = np.zeros((len(pools[t]), n_universe + 1), dtype=np.float32)
        np.put_along_axis(membership, pools[t], 1.0, axis=1)
        top = np.argsort(-scores[t])[:top_k]
        hits = random_draw_masks(rng, (MC_B, n_universe, draw_k)) @ membership.T  # (B, M)
        d_null[:, j] = hits[:, top].mean(axis=1) - hits.mean(axis=1)
    sd = d_null.std(axis=1, ddof=1)
    if (sd == 0).any():
        raise ValueError("MC null 中出现退化 d 序列")
    z_null = d_null.mean(axis=1) / (sd / math.sqrt(len(periods)))
    return {
        "mc_b": MC_B,
        "null_z_mean": round(float(z_null.mean()), 4),
        "null_z_std": round(float(z_null.std()), 4),
        "null_z_max": round(float(z_null.max()), 4),
        "p_phipson_smyth": round(float((np.sum(z_null >= real_z) + 1) / (MC_B + 1)), 6),
    }


def shuffle_diagnostic(null_z: np.ndarray) -> dict:
    """标签置换零分布的校准诊断 — 只核查参数化近似, 不产 p 值。"""
    mean, std = float(null_z.mean()), float(null_z.std())
    ok = abs(mean) <= NULL_Z_MEAN_TOL and NULL_Z_STD_RANGE[0] <= std <= NULL_Z_STD_RANGE[1]
    return {
        "role": "calibration_diagnostic_only",
        "n_shuffles": int(len(null_z)),
        "null_z_mean": round(mean, 4), "null_z_std": round(std, 4),
        "calibration_ok": bool(ok),
        "note": None if ok else "标签置换 null_z 偏离 N(0,1), 参数化 p 需谨慎解读",
    }


def confirmatory_verdict(real_z: float, param_p: float, mc_p: float, alpha: float) -> dict:
    """预注册判定: 正方向 + 参数化与 MC 两轨都过 α 才旗标(合取, 保守)。"""
    return {
        "alpha": alpha,
        "direction_positive": bool(real_z > 0),
        "parametric_pass": bool(real_z > 0 and param_p < alpha),
        "mc_redraw_pass": bool(real_z > 0 and mc_p < alpha),
        "flagged": bool(real_z > 0 and param_p < alpha and mc_p < alpha),
    }
