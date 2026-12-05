"""Path 4 — stage39 CandidatePoolConfig target_size 100→200 同框架验证.

baseline (v83, pool=100) vs new (v91, pool=200)，对 ml_verifier policy 做：
  1. 240 期 paired bootstrap (n=5000) — ml_verifier mean_hits 差异
  2. 11 policy Bonferroni 但仅 ml_verifier 改变（其它 10 policy stage22b 一致）
  3. max-of-N null (n=2, baseline vs new) — single comparison，max-of-N 不太适用
  4. Fat-tail check
  5. hit≥4 / hit≥5 rate 直接对比

判定 (path4 专版):
  V1. ml_verifier hit≥4 rate 提升 ≥ +3pp 绝对                 (path1 V1 是 stage22b 池，已 vacuous)
  V2. paired bootstrap z ≥ +3σ                                (新 vs baseline diff)
  V3. p_one_sided < 0.05                                      (单测，无 Bonferroni 因 only 1 policy)
  V4. fat-tail: 剔除最大单期后 mean_diff 仍 > 0

输出: reports/path4_pool200_validate/{summary.json,final_report.md}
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
RNG_SEED = 20260528

HIT_GE_4_DELTA_THRESHOLD = 0.03   # V1: ml_verifier hit≥4 提升 ≥ 3pp 绝对
Z_THRESHOLD = 3.0                 # V2: z ≥ +3σ
P_THRESHOLD = 0.05                # V3: p_one_sided < 0.05


def load_ml_verifier_hits(path: Path) -> dict[str, int]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {r["period"]: int(r["hits"]) for r in rows if r["policy"] == "ml_verifier"}


def paired_bootstrap(diff: np.ndarray, rng: np.random.Generator, iters: int) -> dict[str, float]:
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


def fat_tail_check(diff: np.ndarray) -> dict[str, Any]:
    if len(diff) <= 1:
        return {"orig_mean": 0.0, "best_period_diff": 0.0, "excl_best_mean": 0.0, "still_positive": False}
    idx = int(np.argmax(np.abs(diff)))
    excl = np.delete(diff, idx)
    return {
        "orig_mean": float(diff.mean()),
        "best_period_idx": idx,
        "best_period_diff": float(diff[idx]),
        "excl_best_mean": float(excl.mean()),
        "still_positive": bool(excl.mean() > 0),
    }


def hit_rates(hits: np.ndarray) -> dict[str, float]:
    n = len(hits)
    return {
        "mean": float(hits.mean()),
        "n_periods": int(n),
        "hit_ge_3_rate": float((hits >= 3).mean()),
        "hit_ge_4_rate": float((hits >= 4).mean()),
        "hit_ge_5_rate": float((hits >= 5).mean()),
        "distribution": {int(k): int((hits == k).sum()) for k in sorted(set(hits.tolist()))},
    }


def pool_summary(report_path: Path) -> dict[str, Any]:
    """Read candidate_pool_summary from stage39_report.json."""
    if not report_path.exists():
        return {}
    r = json.loads(report_path.read_text(encoding="utf-8"))
    return r.get("candidate_pool_summary", {})


def run(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    base_path = ROOT / args.baseline
    new_path = ROOT / args.new

    print(f"[path4] baseline: {base_path}")
    print(f"[path4] new:      {new_path}")

    base = load_ml_verifier_hits(base_path)
    new = load_ml_verifier_hits(new_path)
    periods = sorted(set(base) & set(new))
    n = len(periods)
    if n == 0:
        print("[ERROR] 无共有 period")
        return 1
    base_arr = np.array([base[p] for p in periods], dtype=int)
    new_arr = np.array([new[p] for p in periods], dtype=int)
    diff = new_arr.astype(float) - base_arr.astype(float)

    base_pool = pool_summary(base_path.parent / "stage39_report.json")
    new_pool = pool_summary(new_path.parent / "stage39_report.json")
    print(f"\n=== candidate pool ===")
    print(f"  baseline avg/min/max: {base_pool}")
    print(f"  new      avg/min/max: {new_pool}")

    base_stats = hit_rates(base_arr)
    new_stats = hit_rates(new_arr)
    delta_ge4 = new_stats["hit_ge_4_rate"] - base_stats["hit_ge_4_rate"]
    delta_ge5 = new_stats["hit_ge_5_rate"] - base_stats["hit_ge_5_rate"]

    print(f"\n=== V1. ml_verifier hit≥4 ===")
    print(f"  baseline: mean={base_stats['mean']:.4f}  hit≥4 rate={base_stats['hit_ge_4_rate']:.4f}  hit≥5 rate={base_stats['hit_ge_5_rate']:.4f}")
    print(f"  new:      mean={new_stats['mean']:.4f}  hit≥4 rate={new_stats['hit_ge_4_rate']:.4f}  hit≥5 rate={new_stats['hit_ge_5_rate']:.4f}")
    print(f"  Δ hit≥4: {delta_ge4:+.4f}  (阈值 {HIT_GE_4_DELTA_THRESHOLD:+.4f})  → {'PASS' if delta_ge4 >= HIT_GE_4_DELTA_THRESHOLD else 'FAIL'}")
    print(f"  Δ hit≥5: {delta_ge5:+.4f}")

    boot = paired_bootstrap(diff, rng, BOOTSTRAP_ITERS)
    ft = fat_tail_check(diff)
    print(f"\n=== V2/V3/V4. paired bootstrap ===")
    print(f"  n_periods={n}  mean_diff={boot['mean_diff']:+.4f}  z={boot['z']:+.2f}σ  p={boot['p_one_sided']:.4f}")
    print(f"  fat-tail: best_period_diff={ft['best_period_diff']:+.2f}  excl_best_mean={ft['excl_best_mean']:+.4f}  still_pos={ft['still_positive']}")

    v1 = delta_ge4 >= HIT_GE_4_DELTA_THRESHOLD
    v2 = boot["z"] >= Z_THRESHOLD
    v3 = boot["p_one_sided"] < P_THRESHOLD
    v4 = ft["still_positive"]
    promote = v1 and v2 and v3 and v4

    print(f"\n=== 综合判定 ===")
    print(f"  V1 (Δhit≥4 ≥ +{HIT_GE_4_DELTA_THRESHOLD*100:.0f}pp):     {'PASS' if v1 else 'FAIL'}  (Δ={delta_ge4:+.4f})")
    print(f"  V2 (z ≥ +3σ):              {'PASS' if v2 else 'FAIL'}  (z={boot['z']:+.2f})")
    print(f"  V3 (p < 0.05):             {'PASS' if v3 else 'FAIL'}  (p={boot['p_one_sided']:.4f})")
    print(f"  V4 (FT excl-best > 0):     {'PASS' if v4 else 'FAIL'}  (excl_best={ft['excl_best_mean']:+.4f})")
    print(f"\n  → {'🟢 PROMOTE' if promote else '🔴 FALSIFY → add to run_guard'}")

    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "path4_pool200_validate",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verdict": "promote" if promote else "falsify",
        "validation_criteria": {
            "V1_hit_ge_4_delta_pp": delta_ge4,
            "V1_threshold": HIT_GE_4_DELTA_THRESHOLD,
            "V1_pass": v1,
            "V2_z": boot["z"],
            "V2_threshold": Z_THRESHOLD,
            "V2_pass": v2,
            "V3_p_one_sided": boot["p_one_sided"],
            "V3_threshold": P_THRESHOLD,
            "V3_pass": v3,
            "V4_fat_tail": ft,
            "V4_pass": v4,
        },
        "pool_summary": {"baseline": base_pool, "new": new_pool},
        "ml_verifier_baseline": base_stats,
        "ml_verifier_new": new_stats,
        "paired_bootstrap": boot,
        "n_periods": n,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] wrote {output_dir}/summary.json")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="reports/experiments/v83_stage39_topk30_20260521/stage39_verifier_rows.json")
    parser.add_argument("--new", default="reports/experiments/v91_stage39_pool200_20260528/stage39_verifier_rows.json")
    parser.add_argument("--output", default="reports/path4_pool200_validate")
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
