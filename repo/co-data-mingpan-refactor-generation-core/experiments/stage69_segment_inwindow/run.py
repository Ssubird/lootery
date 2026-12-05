"""Stage69: in-window segmented analysis (NO forecasting)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import Counter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np

from co_data_mingpan.config import load_config
from co_data_mingpan.data.repositories import PredictDataRepository

from experiments.stage66_short_window_persistence.run import PREDICTORS, precompute_misses


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--segment-size", type=int, default=30)
    parser.add_argument("--total-window", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="reports/stage69_segment_inwindow")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = load_config()
    rows = PredictDataRepository(cfg.paths.predict_data).rows()
    history_rows = [r for r in rows if r.get("numbers")]
    draws = [set(int(n) for n in r["numbers"]) for r in history_rows]
    n = len(draws)
    print(f"[stage69] total history = {n} periods")
    print(f"[stage69] precomputing miss matrix ...")
    misses = precompute_misses(draws, rng)

    seg = args.segment_size
    eval_end = n
    eval_start = max(0, n - args.total_window)
    n_segments = (eval_end - eval_start) // seg
    eval_start = eval_end - n_segments * seg
    print(f"[stage69] segmenting idx [{eval_start}, {eval_end}) into {n_segments} segments of {seg} periods")

    SE_seg = 1.94 / np.sqrt(seg)
    BASELINE_MEAN = 5.0
    SIG_Z = 2.0
    print(f"[stage69] 段内 SE={SE_seg:.3f}, z>=2σ 阈值: mean_miss <= {BASELINE_MEAN - SIG_Z*SE_seg:.3f}")

    methods = list(PREDICTORS.keys()) + ["random_kill"]
    segments_data = []
    for s in range(n_segments):
        start = eval_start + s * seg
        end = start + seg
        per_method = {}
        for name in methods:
            arr = misses[name][start:end]
            per_method[name] = {
                "mean_miss": float(arr.mean()),
                "z_vs_random": float((BASELINE_MEAN - arr.mean()) / SE_seg),
                "miss_le_4_rate": float((arr <= 4).mean()),
            }
        kill_methods = [m for m in methods if m != "random_kill"]
        best_name = min(kill_methods, key=lambda m: per_method[m]["mean_miss"])
        worst_name = max(kill_methods, key=lambda m: per_method[m]["mean_miss"])
        segments_data.append({
            "segment_index": s,
            "period_idx": [start, end],
            "best_method": best_name,
            "best_mean_miss": per_method[best_name]["mean_miss"],
            "best_z": per_method[best_name]["z_vs_random"],
            "worst_method": worst_name,
            "worst_mean_miss": per_method[worst_name]["mean_miss"],
            "per_method": per_method,
        })

    best_counter = Counter(s["best_method"] for s in segments_data)
    z_ge_plus2 = sum(1 for s in segments_data if s["best_z"] >= SIG_Z)
    z_le_minus2 = sum(1 for s in segments_data if s["best_z"] <= -SIG_Z)
    best_z_arr = np.array([s["best_z"] for s in segments_data])

    # 连续同一 winner 最长 run
    cur_name = None
    cur_len = 0
    max_run = 0
    for s in segments_data:
        if s["best_method"] == cur_name:
            cur_len += 1
        else:
            cur_name = s["best_method"]
            cur_len = 1
        max_run = max(max_run, cur_len)

    # H0 蒙特卡洛: 如果 winner 在 7 方法间均匀分布
    n_sim = 5000
    sim_max = np.empty(n_sim, dtype=np.int32)
    sim_best_z = np.empty(n_sim, dtype=np.float64)
    n_methods = len(PREDICTORS)
    for i in range(n_sim):
        seq = rng.integers(0, n_methods, n_segments)
        cur = seq[0]
        cl = 1
        mx = 1
        for x in seq[1:]:
            if x == cur:
                cl += 1
                mx = max(mx, cl)
            else:
                cur = x
                cl = 1
        sim_max[i] = mx
        # 在 7 个 N(0, 1) 中取 max, 再求 n_segments 个的均值
        z_vals = rng.normal(size=(n_segments, n_methods))
        sim_best_z[i] = z_vals.max(axis=1).mean()

    p_max_run = float((sim_max >= max_run).mean())
    expected_best_z_h0 = float(sim_best_z.mean())
    p_best_z_mean = float((sim_best_z >= best_z_arr.mean()).mean())

    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "stage69_segment_inwindow",
        "config": {
            "segment_size": seg,
            "n_segments": n_segments,
            "eval_window": [eval_start, eval_end],
            "history_total": n,
            "se_per_segment": SE_seg,
        },
        "aggregate": {
            "best_method_counts": dict(best_counter.most_common()),
            "best_z_mean": float(best_z_arr.mean()),
            "best_z_std": float(best_z_arr.std()),
            "best_z_max": float(best_z_arr.max()),
            "best_z_min": float(best_z_arr.min()),
            "segments_with_best_z_ge_2sigma": z_ge_plus2,
            "segments_with_best_z_le_minus2sigma": z_le_minus2,
            "max_consecutive_same_winner": max_run,
        },
        "h0_random_winner_simulation": {
            "expected_max_run": float(sim_max.mean()),
            "p_max_run_ge_observed": p_max_run,
            "expected_best_z_mean": expected_best_z_h0,
            "p_best_z_mean_ge_observed": p_best_z_mean,
            "note": "H0 = 各段 winner 在 7 方法间随机选 (无 regime); best_z 是 max-of-7 order statistic",
        },
        "segments": segments_data,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== 段间分布 ({n_segments} 段 × {seg} 期) ===")
    print(f"\n各方法当 best winner 次数:")
    for name, cnt in best_counter.most_common():
        print(f"  {name:<18}  {cnt:>3}  ({cnt/n_segments:.1%})")
    print(f"\n段内 best_z (winner z-score):")
    print(f"  mean={best_z_arr.mean():+.3f}σ  std={best_z_arr.std():.3f}σ")
    print(f"  min={best_z_arr.min():+.3f}σ  max={best_z_arr.max():+.3f}σ")
    print(f"  H0 期望 best_z mean = {expected_best_z_h0:+.3f}σ  (p_observed>=H0: {p_best_z_mean:.3f})")
    print(f"  段数 best_z >= +2σ:  {z_ge_plus2}/{n_segments}  ({z_ge_plus2/n_segments:.1%})")
    print(f"  段数 best_z <= -2σ:  {z_le_minus2}/{n_segments}")
    print(f"\n连续同 winner 最长 run = {max_run}")
    print(f"  H0 期望最长 run = {sim_max.mean():.2f}  (p>=观测: {p_max_run:.3f})")
    print(f"\n[OK] wrote {output_dir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
