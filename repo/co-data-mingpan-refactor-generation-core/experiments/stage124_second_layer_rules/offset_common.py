"""Stage124 第二层规则 ±offset 检验 — 共享工具.

快乐8: 每期从 80 选 20, 任意固定 k 号集合的命中数 ~ Hypergeom(80,20,k),
E = k/4, Var = k*(20/80)*(60/80)*(80-k)/79. 严禁二项分布.
"""
import json
import math
from pathlib import Path

import numpy as np

N_TOTAL = 80
N_DRAWN = 20
P_DRAW = N_DRAWN / N_TOTAL
SEED = 123
MC_ROUNDS = 100_000

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "experiments" / "stage123_retrospective_fusion" / "dataset.json"
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
RESULTS_PATH = Path(__file__).resolve().parent / "offset_results.json"

LINES = ("residual", "fusion", "mingpan", "data")
DELTAS = (1, 2)
ALPHA = 0.05


def load_dataset_periods():
    with open(DATASET_PATH, encoding="utf-8") as fh:
        periods = json.load(fh)["periods"]
    for row in periods:
        assert len(set(row["actual"])) == N_DRAWN, row["period"]
    return periods


def load_history_ascending():
    with open(HISTORY_PATH, encoding="utf-8") as fh:
        rows = json.load(fh)
    rows = sorted(rows, key=lambda r: r["period"])
    assert len({r["period"] for r in rows}) == len(rows), "duplicate periods"
    for row in rows:
        nums = row["numbers"]
        assert len(set(nums)) == N_DRAWN and all(1 <= n <= N_TOTAL for n in nums)
    return rows


def offset_set(anchors, delta, exclude):
    """{n±delta | n ∈ anchors} ∩ [1,80] 再减去 exclude, 返回有序列表."""
    out = set()
    for n in anchors:
        for m in (n - delta, n + delta):
            if 1 <= m <= N_TOTAL:
                out.add(m)
    return sorted(out - set(exclude))


def hyper_moments(k):
    """大小为 k 的固定号集的命中数期望/方差 (超几何精确矩)."""
    exp = k * P_DRAW
    var = k * P_DRAW * (1 - P_DRAW) * (N_TOTAL - k) / (N_TOTAL - 1)
    return exp, var


def normal_p_two_sided(z):
    return math.erfc(abs(z) / math.sqrt(2.0))


def mc_p_two_sided(null_sums, observed):
    """经验双侧 p, (count+1)/(R+1) 约定."""
    rounds = len(null_sums)
    p_hi = (1 + int(np.sum(null_sums >= observed))) / (rounds + 1)
    p_lo = (1 + int(np.sum(null_sums <= observed))) / (rounds + 1)
    return min(1.0, 2.0 * min(p_hi, p_lo))


def simulate_membership(rng, rounds):
    """模拟 rounds 次完整 20/80 开奖; bool (rounds, 80), 列 j ↔ 号码 j+1."""
    rand = rng.random((rounds, N_TOTAL))
    idx = np.argpartition(rand, N_DRAWN, axis=1)[:, :N_DRAWN]
    memb = np.zeros((rounds, N_TOTAL), dtype=bool)
    np.put_along_axis(memb, idx, True, axis=1)
    return memb


def prob_at_least_one_neighbor(n):
    """单号 n 的 {n-1,n+1}∩[1,80] 至少一个开出的精确超几何概率."""
    nbrs = [m for m in (n - 1, n + 1) if 1 <= m <= N_TOTAL]
    p_none = math.comb(N_TOTAL - len(nbrs), N_DRAWN) / math.comb(N_TOTAL, N_DRAWN)
    return 1.0 - p_none


def prob_miss_but_neighbor(n):
    """P(本位 n 未开 且 ±1 邻号至少一个开出) 的精确超几何值."""
    nbrs = [m for m in (n - 1, n + 1) if 1 <= m <= N_TOTAL]
    total = math.comb(N_TOTAL, N_DRAWN)
    p_n_miss = math.comb(N_TOTAL - 1, N_DRAWN) / total
    p_all_miss = math.comb(N_TOTAL - 1 - len(nbrs), N_DRAWN) / total
    return p_n_miss - p_all_miss


def direction_of(z, p):
    if p >= ALPHA:
        return "null"
    return "positive" if z > 0 else "negative"
