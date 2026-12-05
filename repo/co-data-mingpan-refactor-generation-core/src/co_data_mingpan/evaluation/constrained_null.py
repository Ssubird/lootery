"""Constrained (matched) null reference for anchor-band style audit signals.

动机：anchor / 邻号带类审计指标（matched-anchor / matched-band 覆盖 actual）的
"均匀随机"期望如果忽略组合约束（例如号码间距 min_distance），会系统性偏高/偏低，
得出假的显著性。这里给出显式组合恒等式 + DP 的计数器，并在其之上构造
block bootstrap / paired permutation / White reality-check 的成对检验。

核心恒等式：从 1..n 选 k 个、两两间距 >= d 的方案数
    C(n - (k-1)*(d-1), k)
（间隙代换 y_i = x_i - (i-1)*(d-1) 把约束化为普通组合）。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import comb
from typing import Iterable, Mapping, Sequence

import numpy as np

# --- 抽样/检验默认参数（显式可调，禁静默） ---
BOOTSTRAP_RESAMPLES = 2000
PERMUTATION_RESAMPLES = 10000
BOOTSTRAP_BLOCK = 10
RC_MULTIPLIERS = (0.5, 1.0, 2.0)
SEED = 20260807


@dataclass(frozen=True)
class ConstraintSpec:
    """组合约束：从 1..universe_size 选 count 个、两两间距 >= min_distance。"""

    universe_size: int
    count: int
    min_distance: int = 1

    def __post_init__(self) -> None:
        if self.universe_size < 1:
            raise ValueError("universe_size must be >= 1")
        if not 0 <= self.count <= self.universe_size:
            raise ValueError("count must be within [0, universe_size]")
        if self.min_distance < 1:
            raise ValueError("min_distance must be >= 1")


def _neighbor_band(number: int, universe_size: int) -> tuple[int, ...]:
    """与 anchor_pipeline 口径一致的 ±1 邻域（含自身，裁剪到 1..n）。"""
    return tuple(
        value
        for value in (int(number) - 1, int(number), int(number) + 1)
        if 1 <= value <= universe_size
    )


def constrained_subset_count(
    spec: ConstraintSpec, forbidden: frozenset[int] = frozenset()
) -> int:
    """Count valid subsets exactly, including arbitrary forbidden numbers."""
    n, k, d = spec.universe_size, spec.count, spec.min_distance
    bad = _validated_forbidden(forbidden, n)
    if k == 0:
        return 1
    if not bad:
        available = n - (k - 1) * (d - 1)
        return comb(available, k) if available >= k else 0
    return _forbidden_dp_count(n, k, d, bad)


def _validated_forbidden(forbidden: frozenset[int], universe_size: int) -> set[int]:
    bad = {int(value) for value in forbidden}
    unknown = [value for value in bad if not 1 <= value <= universe_size]
    if unknown:
        raise ValueError(f"forbidden values outside universe: {sorted(unknown)}")
    return bad


def _forbidden_dp_count(n: int, k: int, d: int, bad: set[int]) -> int:
    """Exact O(n*k) DP with take/skip states indexed by the last chosen value."""
    prefix = [[0] * (k + 1) for _ in range(n + 1)]
    prefix[0][0] = 1
    for value in range(1, n + 1):
        prefix[value][0] = 1
        for chosen in range(1, k + 1):
            take = 0
            if value not in bad:
                predecessor = max(0, value - d)
                take = prefix[predecessor][chosen - 1]
            prefix[value][chosen] = prefix[value - 1][chosen] + take
    return prefix[n][k]


def _enumerate_count(n: int, k: int, d: int, bad: set[int]) -> int:
    """指数级回溯参照实现，仅用于 self_test 的小规模交叉验证。"""
    count = 0
    chosen: list[int] = []

    def walk(start: int) -> None:
        nonlocal count
        if len(chosen) == k:
            count += 1
            return
        for v in range(start, n + 1):
            if v in bad or (chosen and v - chosen[-1] < d):
                continue
            chosen.append(v)
            walk(v + 1)
            chosen.pop()

    walk(1)
    return count


def _naive_dp_count(n: int, k: int, d: int, bad: set[int]) -> int:
    """朴素 DP：g[i][j] = g[i-1][j] + g[i-d][j-1]（i 可选时）。

    该转移隐含 g[i-d] 包含"以 i-d 结尾"的状态，与"选 i"组合后出现
    间距恰好 d-1 的非法对，系统性低估（例如 n=80,k=2,d=4 给 2701 ≠ 2926）。
    保留仅作反例对照，不进任何生产路径。
    """
    rows = [[0] * (k + 1) for _ in range(n + 1)]
    rows[0][0] = 1
    for i in range(1, n + 1):
        rows[i][0] = 1
        for j in range(1, k + 1):
            skip = rows[i - 1][j]
            take = rows[i - d][j - 1] if (i not in bad and i - d >= 0) else 0
            rows[i][j] = skip + take
    return rows[n][k]


def matched_anchor_expected(spec: ConstraintSpec, actual: Iterable[int]) -> float:
    """E[|S ∩ actual|] for a uniformly sampled constrained subset S."""
    total = constrained_subset_count(spec)
    if total == 0:
        return 0.0
    return sum(
        1.0 - constrained_subset_count(spec, frozenset({int(m)})) / total
        for m in set(int(v) for v in actual)
    )


def matched_band_expected(spec: ConstraintSpec, actual: Iterable[int]) -> float:
    """Expected count of actual numbers whose clipped +/-1 band intersects S."""
    total = constrained_subset_count(spec)
    if total == 0:
        return 0.0
    return sum(
        1.0
        - constrained_subset_count(
            spec, frozenset(_neighbor_band(int(m), spec.universe_size))
        )
        / total
        for m in set(int(v) for v in actual)
    )


def _block_bootstrap_ci(
    diffs: np.ndarray, resamples: int, block: int, seed: int
) -> tuple[float, float]:
    n = diffs.size
    if n == 0:
        return (0.0, 0.0)
    block = max(1, min(int(block), n))
    starts = np.arange(0, n, block)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for b in range(resamples):
        picked = rng.choice(starts, size=len(starts), replace=True)
        idx = (picked[:, None] + np.arange(block)).ravel()
        means[b] = diffs[idx[idx < n]].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def _paired_permutation_p(diffs: np.ndarray, resamples: int, seed: int) -> float:
    n = diffs.size
    if n == 0:
        return 1.0
    observed = float(diffs.mean())
    rng = np.random.default_rng(seed + 1)
    count = 0
    for _ in range(resamples):
        signs = rng.choice((-1.0, 1.0), size=n)
        if abs(float((diffs * signs).mean())) >= abs(observed):
            count += 1
    return (count + 1) / (resamples + 1)


def _stationary_bootstrap_mean(
    diffs: np.ndarray, block: int, rng: np.random.Generator
) -> float:
    """平稳自助：几何长度块，近似 reality-check 的时序稳健重采样。"""
    n = diffs.size
    p = 1.0 / max(1, block)
    idx = np.empty(n, dtype=int)
    idx[0] = int(rng.integers(0, n))
    for t in range(1, n):
        idx[t] = int(rng.integers(0, n)) if rng.random() < p else (idx[t - 1] + 1) % n
    return float(diffs[idx].mean())


def _reality_check_p(
    diffs: np.ndarray, resamples: int, block: int, seed: int
) -> float:
    """White (2000) reality check：benchmark 取 l*best、居中、l 个 benchmark 的 max。"""
    n = diffs.size
    if n == 0:
        return 1.0
    observed = max(float(diffs.mean()), 0.0)
    centered = diffs - diffs.mean()
    rng = np.random.default_rng(seed + 2)
    exceed = 0
    for _ in range(resamples):
        worst = 0.0
        for multiplier in RC_MULTIPLIERS:
            stat = _stationary_bootstrap_mean(centered * multiplier, block, rng)
            worst = max(worst, stat)
        if worst >= observed:
            exceed += 1
    return (exceed + 1) / (resamples + 1)


@dataclass(frozen=True)
class MatchedNullResult:
    """matched-null 审计结果：观测 vs 约束期望 vs 无约束期望 + 三重检验。"""

    null_id: str
    periods: int
    observed_mean: float
    matched_expected_mean: float
    unconstrained_expected_mean: float
    lift: float
    block_bootstrap_ci95: tuple[float, float]
    paired_permutation_p: float
    reality_check_p: float
    meta: dict = field(default_factory=dict, compare=False)


def build_matched_null_result(
    null_id: str,
    observed: Sequence[float],
    matched_expected: Sequence[float],
    unconstrained_expected: Sequence[float],
    *,
    resamples_bootstrap: int = BOOTSTRAP_RESAMPLES,
    resamples_permutation: int = PERMUTATION_RESAMPLES,
    block: int = BOOTSTRAP_BLOCK,
    seed: int = SEED,
) -> MatchedNullResult:
    obs = np.asarray(observed, dtype=float)
    me = np.asarray(matched_expected, dtype=float)
    ue = np.asarray(unconstrained_expected, dtype=float)
    if not (obs.size == me.size == ue.size):
        raise ValueError("observed / matched_expected / unconstrained_expected 长度不一致")
    if obs.size == 0:
        raise ValueError("empty periods")
    diffs = obs - me
    obs_mean = float(obs.mean())
    me_mean = float(me.mean())
    return MatchedNullResult(
        null_id=str(null_id),
        periods=int(obs.size),
        observed_mean=obs_mean,
        matched_expected_mean=me_mean,
        unconstrained_expected_mean=float(ue.mean()),
        lift=obs_mean / me_mean if me_mean else 0.0,
        block_bootstrap_ci95=_block_bootstrap_ci(diffs, resamples_bootstrap, block, seed),
        paired_permutation_p=_paired_permutation_p(diffs, resamples_permutation, seed),
        reality_check_p=_reality_check_p(diffs, resamples_bootstrap, block, seed),
        meta={"block": int(block), "seed": int(seed)},
    )


def self_test() -> dict[str, object]:
    """组合恒等式自检 + 期望口径交叉验证。"""
    checks: dict[str, object] = {}

    spec_d4 = ConstraintSpec(universe_size=80, count=2, min_distance=4)
    got = constrained_subset_count(spec_d4)
    checks["n80_k2_d4"] = {"got": got, "want": comb(77, 2), "ok": got == comb(77, 2) == 2926}

    spec_d1 = ConstraintSpec(universe_size=80, count=2, min_distance=1)
    got = constrained_subset_count(spec_d1)
    checks["n80_k2_d1"] = {"got": got, "want": comb(80, 2), "ok": got == comb(80, 2) == 3160}

    # 朴素 DP（g[i-d] 转移）的反例记录：d=4 时低估为 2701 ≠ 恒等式 2926，
    # 这正是 forbidden 生产路径不走该 DP 的原因。
    dp_empty = _naive_dp_count(80, 2, 4, set())
    checks["naive_dp_counterexample_d4"] = {
        "got": dp_empty,
        "want": 2926,
        "ok": dp_empty == 2701 and dp_empty != 2926,
    }

    # DP 正确性：n=6,k=2,d=3 暴力枚举 = {1,4},{1,5},{1,6},{2,5},{2,6},{3,6} = 6
    spec_small = ConstraintSpec(universe_size=6, count=2, min_distance=3)
    brute = sum(1 for a in range(1, 7) for b in range(a + 3, 7))
    got = constrained_subset_count(spec_small)
    checks["n6_k2_d3_vs_bruteforce"] = {"got": got, "want": brute, "ok": got == brute == 6}

    # forbidden 路径与暴力枚举一致（n=8,k=2,d=3,forbidden={4}）→ 12
    spec_f = ConstraintSpec(universe_size=8, count=2, min_distance=3)
    brute_f = sum(1 for a in range(1, 9) for b in range(a + 3, 9) if 4 not in (a, b))
    got_f = constrained_subset_count(spec_f, frozenset({4}))
    checks["n8_k2_d3_forbidden4_vs_bruteforce"] = {
        "got": got_f,
        "want": brute_f,
        "ok": got_f == brute_f == 12,
    }

    # 邻域 forbidden（band 口径）：n=10,k=2,d=2,forbidden=band(5)={4,5,6}
    spec_b = ConstraintSpec(universe_size=10, count=2, min_distance=2)
    brute_b = sum(
        1
        for a in range(1, 11)
        for b in range(a + 2, 11)
        if not {a, b} & {4, 5, 6}
    )
    got_b = constrained_subset_count(spec_b, frozenset({4, 5, 6}))
    checks["n10_k2_d2_band_forbidden_vs_bruteforce"] = {
        "got": got_b,
        "want": brute_b,
        "ok": got_b == brute_b,
    }

    # 朴素 DP 反例在小规模同样成立：无 forbidden 时也会偏离恒等式
    naive_deviates = any(
        _naive_dp_count(n_, k_, d_, set())
        != (comb(n_ - (k_ - 1) * (d_ - 1), k_) if n_ - (k_ - 1) * (d_ - 1) >= k_ else 0)
        for n_ in (6, 8, 10, 12)
        for k_ in (2, 3)
        for d_ in (2, 3)
    )
    checks["naive_dp_deviates_from_identity"] = {"ok": naive_deviates}

    # d=1 时 forbidden={m}：C(60,2) - 59 = 1770 - 59 = 1711
    spec_f1 = ConstraintSpec(universe_size=60, count=2, min_distance=1)
    got_f1 = constrained_subset_count(spec_f1, frozenset({30}))
    checks["n60_k2_d1_forbidden_one"] = {
        "got": got_f1,
        "want": comb(60, 2) - 59,
        "ok": got_f1 == comb(60, 2) - 59 == 1711,
    }

    # 无约束期望口径：C(80,2) 下 P(m∈S)=2/80，matched_anchor 期望 = 20*0.025 = 0.5
    spec_un = ConstraintSpec(universe_size=80, count=2, min_distance=1)
    actual20 = set(range(1, 21))
    exp_un = matched_anchor_expected(spec_un, actual20)
    checks["unconstrained_anchor_expected_20draws"] = {
        "got": exp_un,
        "want": 0.5,
        "ok": abs(exp_un - 0.5) < 1e-12,
    }

    # 同构 keno 口径（可枚举规模）：n=30,k=6,d=1，actual 6 个 → 期望 6*6/30 = 1.2
    spec_keno = ConstraintSpec(universe_size=30, count=6, min_distance=1)
    actual6 = set(range(1, 7))
    exp_keno = matched_anchor_expected(spec_keno, actual6)
    checks["keno_like_anchor_expected"] = {
        "got": exp_keno,
        "want": 1.2,
        "ok": abs(exp_keno - 1.2) < 1e-9,
    }

    # band 期望 >= anchor 期望（邻域覆盖概率恒 >= 点命中概率）
    exp_band = matched_band_expected(spec_keno, actual6)
    checks["band_ge_anchor"] = {
        "got": exp_band,
        "want_gte": exp_keno,
        "ok": exp_band >= exp_keno,
    }

    # Full keno8 scale must remain exact and executable.
    spec_big = ConstraintSpec(universe_size=80, count=20, min_distance=1)
    got_big = constrained_subset_count(spec_big, frozenset({40}))
    checks["n80_k20_forbidden_one"] = {
        "got": got_big,
        "want": comb(79, 20),
        "ok": got_big == comb(79, 20),
    }

    checks["all_ok"] = all(
        bool(v["ok"]) for v in checks.values() if isinstance(v, dict) and "ok" in v
    )
    return checks


PERIOD_SAMPLING_UNIT = "period"


def matched_ticket_metrics(
    null_id: str,
    spec: ConstraintSpec,
    rows: Sequence[Mapping[str, object]],
    *,
    draw_size: int,
) -> MatchedNullResult:
    """Audit one fixed ticket period by period against its matched null.

    ``rows`` carry ``hits`` (observed overlap) and ``actual`` (the realised draw).
    With no settled period yet the result is explicitly ``pending_forward`` rather
    than an invented effect: observed lift stays 0 and every test stays maximal.
    """
    if not rows:
        return _pending_matched_result(null_id, spec, draw_size)
    observed = [float(row["hits"]) for row in rows]
    expected = [matched_anchor_expected(spec, row.get("actual") or []) for row in rows]
    result = build_matched_null_result(null_id, observed, expected, expected)
    return replace(result, meta={**result.meta, "sampling_unit": PERIOD_SAMPLING_UNIT})


def _pending_matched_result(
    null_id: str,
    spec: ConstraintSpec,
    draw_size: int,
) -> MatchedNullResult:
    a_priori = spec.count * draw_size / spec.universe_size
    return MatchedNullResult(
        null_id=null_id,
        periods=0,
        observed_mean=0.0,
        matched_expected_mean=a_priori,
        unconstrained_expected_mean=a_priori,
        lift=0.0,
        block_bootstrap_ci95=(0.0, 0.0),
        paired_permutation_p=1.0,
        reality_check_p=1.0,
        meta={"sampling_unit": PERIOD_SAMPLING_UNIT, "status": "pending_forward"},
    )


if __name__ == "__main__":
    import json

    print(json.dumps(self_test(), indent=2, ensure_ascii=False))
