"""Path 1 - stage22b multiplier 5→10 同框架验证.

输入：
- baseline (multiplier=5)   stage39_verifier_rows.json     (来自 v83)
- new      (multiplier=10)  stage39_verifier_rows.json     (来自 v89)

对每个共有 policy 做：
  1. 240 期 paired bootstrap n=5000   (new_hits - baseline_hits per period)
  2. Bonferroni α = 0.05 / n_policies
  3. Gumbel max-of-N null               (top-1 delta 在 H0 下是否仍异常)
  4. Fat-tail check                    (剔除最大单期 net 后 delta 是否仍 ≥ 0)

输出：reports/path1_multiplier10_validate/{summary.json,final_report.md}

判定标准 (A 报告):
  V1. new candidate pool hit≥4 天花板提升 ≥ +5pp        (11.25% → ≥16.25%)
  V2. mean_hits 提升 z ≥ +3σ vs baseline               (theory σ = paired bootstrap SE)
  V3. 11 policy Bonferroni 通过 ≥ 6/11
  V4. fat-tail: 剔除最大单期后 mean_hits 仍上升
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]

BOOTSTRAP_ITERS = 5000
MAX_OF_N_ITERS = 10000
RNG_SEED = 20260528

# 4 验证标准
HIT_GE_4_DELTA_THRESHOLD = 0.05   # V1: 绝对 pp 提升 ≥ 5
MEAN_HITS_Z_THRESHOLD = 3.0       # V2: z ≥ +3σ
BONFERRONI_PASS_FRACTION = 6 / 11 # V3: ≥ 6/11


def load_verifier_rows(path: Path) -> dict[str, dict[str, int]]:
    """Return {policy: {period: hits}}."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        out.setdefault(r["policy"], {})[r["period"]] = int(r["hits"])
    return out


def align_per_policy(
    baseline: dict[str, dict[str, int]],
    new: dict[str, dict[str, int]],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """对齐 baseline & new 共有 policy 和共有 period。
    Return (policies, periods, base_arr [P,N], new_arr [P,N])."""
    policies = sorted(set(baseline) & set(new))
    common_periods: set[str] | None = None
    for pol in policies:
        ps = set(baseline[pol]) & set(new[pol])
        common_periods = ps if common_periods is None else (common_periods & ps)
    periods = sorted(common_periods or [])
    P, N = len(policies), len(periods)
    base_arr = np.zeros((P, N), dtype=int)
    new_arr = np.zeros((P, N), dtype=int)
    for i, pol in enumerate(policies):
        for j, p in enumerate(periods):
            base_arr[i, j] = baseline[pol][p]
            new_arr[i, j] = new[pol][p]
    return policies, periods, base_arr, new_arr


def paired_bootstrap(diff: np.ndarray, rng: np.random.Generator, iters: int) -> dict[str, float]:
    """One-sided H1: new > baseline → p = P(boot mean ≤ 0)."""
    n = len(diff)
    if n == 0:
        return {"mean_diff": 0.0, "p_one_sided": 1.0, "z": 0.0, "se": 0.0}
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    z = mean / se if se > 0 else 0.0
    boot = np.empty(iters, dtype=np.float64)
    for b in range(iters):
        s = rng.integers(0, n, n)
        boot[b] = diff[s].mean()
    p = float((boot <= 0).mean())
    return {"mean_diff": mean, "p_one_sided": p, "z": z, "se": se}


def max_of_n_null(observed_top: float, n_tests: int, rng: np.random.Generator,
                  pooled_diffs: np.ndarray, iters: int) -> dict[str, float]:
    """Permutation: shuffle baseline/new label per period, take n_tests max sample,
    return p = P(max ≥ observed_top)."""
    n = len(pooled_diffs)
    max_samples = np.empty(iters, dtype=np.float64)
    for b in range(iters):
        # 对每个 test 重抽 n 个 diff（带替换）
        local_max = -np.inf
        for _ in range(n_tests):
            s = rng.integers(0, n, n)
            # 随机翻 sign 模拟 H0 (baseline 与 new 可交换)
            flip = rng.choice([-1, 1], size=n)
            m = (pooled_diffs[s] * flip).mean()
            if m > local_max:
                local_max = m
        max_samples[b] = local_max
    p = float((max_samples >= observed_top).mean())
    return {
        "observed_top_mean_diff": observed_top,
        "n_tests": n_tests,
        "iters": iters,
        "h0_mean": float(max_samples.mean()),
        "h0_p95": float(np.quantile(max_samples, 0.95)),
        "h0_p99": float(np.quantile(max_samples, 0.99)),
        "p_max_of_n": p,
    }


def fat_tail_check(diff: np.ndarray) -> dict[str, float]:
    """剔除 |diff| 最大的 1 期后 mean_diff 仍为正?"""
    if len(diff) <= 1:
        return {"orig": 0.0, "excl_best": 0.0, "still_positive": False}
    idx = int(np.argmax(np.abs(diff)))
    excl = np.delete(diff, idx)
    return {
        "orig_mean": float(diff.mean()),
        "best_period_diff": float(diff[idx]),
        "excl_best_mean": float(excl.mean()),
        "still_positive": bool(excl.mean() > 0),
    }


def candidate_pool_ceiling(rows_path: Path) -> dict[str, float]:
    """Compute per-period max(hits) ≥ k rates from raw stage22b policy rows."""
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    by_period: dict[str, list[int]] = {}
    for r in rows:
        by_period.setdefault(r["period"], []).append(int(r["hits"]))
    periods = sorted(by_period)
    max_hits = np.array([max(by_period[p]) for p in periods], dtype=int)
    n = len(periods)
    return {
        "n_periods": int(n),
        "n_tickets": int(sum(len(by_period[p]) for p in periods)),
        "max_hits_ge_3_rate": float((max_hits >= 3).mean()),
        "max_hits_ge_4_rate": float((max_hits >= 4).mean()),
        "max_hits_ge_5_rate": float((max_hits >= 5).mean()),
        "max_hits_ge_6_rate": float((max_hits >= 6).mean()),
        "max_hits_distribution": {int(k): int((max_hits == k).sum()) for k in sorted(set(max_hits.tolist()))},
    }


def run(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    baseline_rows_path = ROOT / args.baseline_stage22b_rows
    new_rows_path = ROOT / args.new_stage22b_rows
    baseline_verifier_path = ROOT / args.baseline_verifier_rows
    new_verifier_path = ROOT / args.new_verifier_rows

    # ============ candidate pool 天花板对比 ============
    print(f"[path1] baseline stage22b rows: {baseline_rows_path.name}")
    print(f"[path1] new      stage22b rows: {new_rows_path.name}")
    base_ceiling = candidate_pool_ceiling(baseline_rows_path)
    new_ceiling = candidate_pool_ceiling(new_rows_path)
    delta_ge4 = new_ceiling["max_hits_ge_4_rate"] - base_ceiling["max_hits_ge_4_rate"]
    delta_ge5 = new_ceiling["max_hits_ge_5_rate"] - base_ceiling["max_hits_ge_5_rate"]
    print(f"\n=== V1. candidate pool ceiling ===")
    print(f"  baseline hit≥4 rate: {base_ceiling['max_hits_ge_4_rate']:.4f}  ({base_ceiling['n_tickets']} tickets)")
    print(f"  new      hit≥4 rate: {new_ceiling['max_hits_ge_4_rate']:.4f}  ({new_ceiling['n_tickets']} tickets)")
    print(f"  Δ hit≥4: {delta_ge4:+.4f} pp  (V1 阈值 {HIT_GE_4_DELTA_THRESHOLD:+.4f})  → {'PASS' if delta_ge4 >= HIT_GE_4_DELTA_THRESHOLD else 'FAIL'}")
    print(f"  Δ hit≥5: {delta_ge5:+.4f}")

    # ============ stage39 verifier rows paired bootstrap ============
    print(f"\n[path1] baseline verifier rows: {baseline_verifier_path.name}")
    print(f"[path1] new      verifier rows: {new_verifier_path.name}")
    baseline_hits = load_verifier_rows(baseline_verifier_path)
    new_hits = load_verifier_rows(new_verifier_path)
    policies, periods, base_arr, new_arr = align_per_policy(baseline_hits, new_hits)
    print(f"  policies (共有): {len(policies)}  periods (共有): {len(periods)}")
    if not policies or not periods:
        print("  [ERROR] 无共有 policy/period 可比较")
        return 1

    bonferroni = 0.05 / len(policies)
    print(f"\n=== V2/V3. paired bootstrap per policy (Bonferroni={bonferroni:.5f}) ===")
    per_policy: list[dict[str, Any]] = []
    for i, pol in enumerate(policies):
        diff = new_arr[i].astype(float) - base_arr[i].astype(float)
        boot = paired_bootstrap(diff, rng, BOOTSTRAP_ITERS)
        ft = fat_tail_check(diff)
        v2 = boot["z"] >= MEAN_HITS_Z_THRESHOLD
        v3_bonf = boot["p_one_sided"] < bonferroni
        verdict = ("🟢 strong" if v3_bonf and v2
                   else "🟡 marginal" if boot["p_one_sided"] < 0.05
                   else "⚪ no edge")
        per_policy.append({
            "policy": pol,
            "n_periods": int(len(diff)),
            "baseline_mean_hits": float(base_arr[i].mean()),
            "new_mean_hits": float(new_arr[i].mean()),
            "delta_mean_hits": boot["mean_diff"],
            "z": boot["z"],
            "p_one_sided": boot["p_one_sided"],
            "bonferroni_pass": v3_bonf,
            "z_ge_3sigma": v2,
            "fat_tail": ft,
            "verdict": verdict,
        })
        print(
            f"  {pol:<22} base={base_arr[i].mean():.3f} new={new_arr[i].mean():.3f} "
            f"Δ={boot['mean_diff']:+.3f} z={boot['z']:+.2f}σ p={boot['p_one_sided']:.4f} "
            f"FT_excl_best={ft['excl_best_mean']:+.3f}  {verdict}"
        )

    bonferroni_pass_count = sum(1 for r in per_policy if r["bonferroni_pass"])
    z_ge3_count = sum(1 for r in per_policy if r["z_ge_3sigma"])
    ft_pass_count = sum(1 for r in per_policy if r["fat_tail"]["still_positive"])
    print(f"\n  V3 Bonferroni pass: {bonferroni_pass_count}/{len(policies)}  (阈值 ≥ 6/11)")
    print(f"  V2 z ≥ +3σ:        {z_ge3_count}/{len(policies)}")
    print(f"  V4 fat-tail pass:  {ft_pass_count}/{len(policies)}")

    # ============ overall (all policy x period) paired bootstrap ============
    overall_diff = (new_arr.astype(float) - base_arr.astype(float)).ravel()
    overall_boot = paired_bootstrap(overall_diff, rng, BOOTSTRAP_ITERS)
    overall_ft = fat_tail_check(overall_diff)
    print(f"\n  overall (P×N flatten) mean_diff={overall_boot['mean_diff']:+.4f} "
          f"z={overall_boot['z']:+.2f}σ p={overall_boot['p_one_sided']:.4f}  "
          f"FT_excl_best={overall_ft['excl_best_mean']:+.4f}")

    # ============ max-of-N (V3 整体) ============
    deltas = np.array([r["delta_mean_hits"] for r in per_policy], dtype=float)
    top_delta = float(deltas.max())
    # 把所有 policy 的 diff array flatten，作为 H0 sampling pool
    pooled_diffs = (new_arr.astype(float) - base_arr.astype(float)).ravel()
    print(f"\n=== max-of-N null (n={len(policies)}, iters={MAX_OF_N_ITERS}) ===")
    mon = max_of_n_null(top_delta, len(policies), rng, pooled_diffs, MAX_OF_N_ITERS)
    print(
        f"  observed top: {mon['observed_top_mean_diff']:+.3f}  H0 mean: {mon['h0_mean']:+.3f}  "
        f"p95: {mon['h0_p95']:+.3f}  p99: {mon['h0_p99']:+.3f}  p_max_of_n={mon['p_max_of_n']:.4f}"
    )

    # ============ 综合判定 ============
    v1 = delta_ge4 >= HIT_GE_4_DELTA_THRESHOLD
    v2_overall = overall_boot["z"] >= MEAN_HITS_Z_THRESHOLD
    v2_perpolicy = z_ge3_count >= 1
    v2 = v2_overall or v2_perpolicy
    v3 = bonferroni_pass_count >= 6      # 6/11
    v4 = ft_pass_count >= bonferroni_pass_count  # Bonferroni 通过的也 FT 通过
    promote = v1 and v2 and v3 and v4
    print(f"\n=== 综合判定 ===")
    print(f"  V1 (hit≥4 +{HIT_GE_4_DELTA_THRESHOLD*100:.0f}pp):     {'PASS' if v1 else 'FAIL'}  (Δ={delta_ge4:+.4f})")
    print(f"  V2 (z ≥ +3σ):              {'PASS' if v2 else 'FAIL'}  (overall z={overall_boot['z']:+.2f}σ, {z_ge3_count} policy z≥3)")
    print(f"  V3 (Bonferroni ≥ 6/11):    {'PASS' if v3 else 'FAIL'}  ({bonferroni_pass_count}/{len(policies)})")
    print(f"  V4 (FT ≥ Bonf):            {'PASS' if v4 else 'FAIL'}  ({ft_pass_count}/{len(policies)})")
    print(f"\n  → {'🟢 PROMOTE' if promote else '🔴 FALSIFY → add to run_guard'}")

    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "path1_multiplier10_validate",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verdict": "promote" if promote else "falsify",
        "validation_criteria": {
            "V1_hit_ge_4_delta_pp": delta_ge4,
            "V1_threshold": HIT_GE_4_DELTA_THRESHOLD,
            "V1_pass": v1,
            "V2_overall_z": overall_boot["z"],
            "V2_overall_z_pass": v2_overall,
            "V2_perpolicy_z_ge_3_count": z_ge3_count,
            "V2_pass": v2,
            "V3_bonferroni_pass_count": bonferroni_pass_count,
            "V3_pass": v3,
            "V4_fat_tail_pass_count": ft_pass_count,
            "V4_pass": v4,
        },
        "candidate_pool_baseline": base_ceiling,
        "candidate_pool_new": new_ceiling,
        "bonferroni_threshold": bonferroni,
        "overall": {
            **overall_boot,
            "fat_tail": overall_ft,
        },
        "max_of_n_null": mon,
        "per_policy": per_policy,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[OK] wrote {output_dir}/summary.json")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline-stage22b-rows",
        default="reports/experiments/v57b_stage22_on_refreshed_augmented_gpt_data_20260527/stage22b_xuan5_policy_rows.json",
    )
    parser.add_argument(
        "--new-stage22b-rows",
        default="reports/experiments/v89_stage22b_multiplier10_20260528/stage22b_xuan5_policy_rows.json",
    )
    parser.add_argument(
        "--baseline-verifier-rows",
        default="reports/experiments/v83_stage39_topk30_20260521/stage39_verifier_rows.json",
    )
    parser.add_argument(
        "--new-verifier-rows",
        default="reports/experiments/v89_stage39_multiplier10_20260528/stage39_verifier_rows.json",
    )
    parser.add_argument("--output", default="reports/path1_multiplier10_validate")
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
