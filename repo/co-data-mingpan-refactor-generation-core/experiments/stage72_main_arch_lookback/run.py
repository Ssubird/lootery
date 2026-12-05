"""Stage72: 主架构 lookback sensitivity test.

问题: 主链 (mingpan_line + data_line fusion) 如果只用 last-N 期数据生成 ranking,
top-12 candidate pool 命中率 vs full-history 是否显著下降 / 持平 / 反升?

Metric:
  对 last-eval 期每期, 取 top-12 候选池, 测 |pool ∩ actual_20| 分布。
  H0 (random): mean=12*20/80=3.0, std≈1.39 (hypergeometric)
  主链应显著优于 random; 短窗版若持平甚至超过 full-history, 则证明长 history 不需要。

Lookback configs:
  full       : 全部历史
  last30     : 仅最近 30 期
  last60     : 仅最近 60 期
  last120    : 仅最近 120 期
  last240    : 仅最近 240 期
  random     : 完全随机 baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np

from co_data_mingpan.config import load_config
from co_data_mingpan.data.repositories import PredictDataRepository
from co_data_mingpan.sources.native import (
    mingpan_scores_for_target,
    native_data_scores,
    combine_scores,
    ranked_numbers,
    FUSION_MINGPAN_WEIGHT,
    FUSION_DATA_WEIGHT,
)

POOL_SIZE = 12


def fusion_top_k(target_row, history_rows, k: int = POOL_SIZE) -> list[int]:
    """Compute fusion top-k for given target + history slice."""
    mingpan = mingpan_scores_for_target(target_row, history_rows)
    data = native_data_scores(history_rows) if len(history_rows) >= 24 else {}
    if data:
        fusion = combine_scores(mingpan, data, FUSION_MINGPAN_WEIGHT, FUSION_DATA_WEIGHT)
    else:
        fusion = mingpan
    return list(ranked_numbers(fusion))[:k]


def random_top_k(rng: np.random.Generator, k: int = POOL_SIZE) -> list[int]:
    return rng.choice(range(1, 81), size=k, replace=False).tolist()


LOOKBACKS = {
    "fusion_full": None,
    "fusion_last30": 30,
    "fusion_last60": 60,
    "fusion_last120": 120,
    "fusion_last240": 240,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--last-n", type=int, default=300, help="eval window")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--output", default="reports/stage72_main_arch_lookback")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = load_config()
    rows = PredictDataRepository(cfg.paths.predict_data).rows()
    # 只保留有 numbers 的历史行 (已开奖)
    history_rows_all = [r for r in rows if r.get("numbers")]
    n = len(history_rows_all)
    # eval window: 最后 last_n 期, idx [n-last_n, n)
    start = max(240, n - args.last_n)  # 留 240 期 warm-up 保证 last240 有数据
    n_eval = n - start
    print(f"[stage72] total settled rows={n}, eval idx [{start}, {n}), eval periods={n_eval}")

    hits_per_config: dict[str, list[int]] = {name: [] for name in LOOKBACKS}
    hits_per_config["random_top12"] = []

    for idx in range(start, n):
        target_row = history_rows_all[idx]
        actual = set(int(x) for x in target_row["numbers"])
        for name, lookback in LOOKBACKS.items():
            if lookback is None:
                hist = history_rows_all[:idx]
            else:
                hist = history_rows_all[max(0, idx - lookback):idx]
            pool = set(fusion_top_k(target_row, hist))
            hits_per_config[name].append(len(pool & actual))
        rand_pool = set(random_top_k(rng))
        hits_per_config["random_top12"].append(len(rand_pool & actual))
        if (idx - start) % 50 == 0:
            print(f"  [progress] idx={idx} ({idx-start+1}/{n_eval})")

    # Hypergeometric random baseline H(80, 20, 12): E=3.0, σ ≈ 1.39
    BASELINE_MEAN = 12 * 20 / 80
    BASELINE_VAR = 12 * 20 / 80 * (80 - 20) / 80 * (80 - 12) / (80 - 1)
    BASELINE_STD = float(np.sqrt(BASELINE_VAR))
    SE = BASELINE_STD / np.sqrt(n_eval)
    print(f"\n=== Random baseline H(80,20,12): E={BASELINE_MEAN:.3f}, σ={BASELINE_STD:.3f}, SE_n={SE:.3f}")

    results = {}
    random_arr = np.array(hits_per_config["random_top12"])
    print(f"\n=== Hit-rate per config (eval={n_eval}, pool=top-12) ===")
    for name in list(LOOKBACKS) + ["random_top12"]:
        arr = np.array(hits_per_config[name])
        mean_hit = float(arr.mean())
        z = float((mean_hit - BASELINE_MEAN) / SE)
        # Paired bootstrap vs random
        diff = arr - random_arr
        boot_means = np.empty(args.bootstrap_n, dtype=np.float64)
        for b in range(args.bootstrap_n):
            sample = rng.integers(0, n_eval, n_eval)
            boot_means[b] = diff[sample].mean()
        p_not_better = float((boot_means <= 0).mean())
        results[name] = {
            "mean_hit": mean_hit,
            "std_hit": float(arr.std()),
            "z_vs_random_theoretical": z,
            "hit_ge_3_rate": float((arr >= 3).mean()),
            "hit_ge_4_rate": float((arr >= 4).mean()),
            "hit_ge_5_rate": float((arr >= 5).mean()),
            "hit_ge_6_rate": float((arr >= 6).mean()),
            "observed_mean_diff_vs_random": float(diff.mean()),
            "p_method_not_better_than_random": p_not_better,
        }
        verdict = "🟢 显著优于 random" if p_not_better < 0.05 else ("🟡 边缘" if p_not_better < 0.20 else "⚪ 无 edge")
        print(f"  {name:<18} mean_hit={mean_hit:.3f}  z={z:+.2f}σ  diff={diff.mean():+.3f}  p={p_not_better:.3f}  hit≥4={results[name]['hit_ge_4_rate']:.1%}  {verdict}")

    # Pairwise: 各 short-window 是否显著 differ from fusion_full?
    full_arr = np.array(hits_per_config["fusion_full"])
    pair_vs_full = {}
    print(f"\n=== Each lookback vs fusion_full ===")
    for name in LOOKBACKS:
        if name == "fusion_full":
            continue
        arr = np.array(hits_per_config[name])
        diff = arr - full_arr
        boot_means = np.empty(args.bootstrap_n, dtype=np.float64)
        for b in range(args.bootstrap_n):
            sample = rng.integers(0, n_eval, n_eval)
            boot_means[b] = diff[sample].mean()
        # two-sided test
        p_two = 2 * min((boot_means <= 0).mean(), (boot_means >= 0).mean())
        pair_vs_full[name] = {
            "observed_mean_diff_vs_full": float(diff.mean()),
            "p_two_sided": float(p_two),
        }
        sign = "下降" if diff.mean() < 0 else "上升"
        print(f"  {name:<18} diff_vs_full={diff.mean():+.4f}  p={p_two:.3f}  ({sign})")

    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "stage72_main_arch_lookback",
        "eval_periods": n_eval,
        "pool_size": POOL_SIZE,
        "baseline_theoretical": {
            "E": BASELINE_MEAN,
            "sigma": BASELINE_STD,
        },
        "results": results,
        "pair_vs_fusion_full": pair_vs_full,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] wrote {output_dir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
