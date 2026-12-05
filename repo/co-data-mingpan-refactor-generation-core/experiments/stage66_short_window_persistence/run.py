"""Stage66: short-window regime persistence test.

User hypothesis: 不追求长期 edge, 只追求 last-30 期最准的方法在 next-K 期继续准。

设计:
  - 复用 stage65 的 7 个 predictors + random + mingpan_bottom20
  - 在每个时间点 idx, 用 last-30 期 mean_miss 排序选 winner
  - 锁定该 winner 用于 next-K 期 (K=1, 5, 10), 记录实际 miss
  - 对比基线:
    a) random_kill (sampling baseline)
    b) oracle_best_overall (用整个窗口选 best, 假设上限)
    c) fixed_<method> (固定用某个方法, 没切换)
    d) avg_all (取所有方法 miss 的平均)

判定:
  - rolling_best 显著优于 random_kill (z ≥ 2σ) → regime 是真的
  - rolling_best ≤ random_kill, 或 < fixed-best → 选择本身是 hindsight illusion
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np

from co_data_mingpan.config import load_config
from co_data_mingpan.data.repositories import PredictDataRepository

from experiments.stage65_kill_heuristics.run import (
    KENO_RANGE,
    KILL_SIZE,
    cold_kill,
    dispersion_kill,
    hot_kill,
    prime_kill,
    row_col_kill,
    sum_pair_kill,
    tail_kill,
)

PREDICTORS = {
    "hot_kill": lambda draws: hot_kill(draws),
    "cold_kill": lambda draws: cold_kill(draws),
    "tail_kill": lambda draws: tail_kill(draws),
    "prime_kill": lambda draws: prime_kill(draws),
    "row_col_kill": lambda draws: row_col_kill(draws),
    "dispersion_kill": lambda draws: dispersion_kill(draws),
    "sum_pair_kill": lambda draws: sum_pair_kill(draws),
}


def precompute_misses(draws: list[set[int]], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """对每个 idx 计算每个 predictor 的 miss; 也算 random baseline."""
    n = len(draws)
    misses: dict[str, np.ndarray] = {name: np.zeros(n, dtype=np.int32) for name in PREDICTORS}
    misses["random_kill"] = np.zeros(n, dtype=np.int32)
    for idx in range(n):
        history = draws[:idx]
        actual = draws[idx]
        for name, fn in PREDICTORS.items():
            kills = set(fn(history))
            misses[name][idx] = len(kills & actual)
        rand_kills = set(rng.choice(KENO_RANGE, size=KILL_SIZE, replace=False).tolist())
        misses["random_kill"][idx] = len(rand_kills & actual)
    return misses


def rolling_best_select(
    misses: dict[str, np.ndarray],
    idx: int,
    lookback: int,
) -> str:
    """用 last `lookback` 期 mean_miss 选 winner。"""
    start = max(0, idx - lookback)
    if start == idx:
        return next(iter(PREDICTORS))
    best = None
    best_mean = float("inf")
    for name in PREDICTORS:
        m = misses[name][start:idx].mean()
        if m < best_mean:
            best_mean = m
            best = name
    return best


def evaluate_rolling(
    misses: dict[str, np.ndarray],
    eval_start: int,
    eval_end: int,
    lookback: int,
    lock_k: int,
) -> dict:
    """从 eval_start 开始, 每 lock_k 期重新选 winner, 锁定 lock_k 期。"""
    chosen_misses: list[int] = []
    chosen_names: list[str] = []
    selections: list[dict] = []
    idx = eval_start
    while idx < eval_end:
        winner = rolling_best_select(misses, idx, lookback)
        # apply for next lock_k periods
        end = min(idx + lock_k, eval_end)
        for j in range(idx, end):
            chosen_misses.append(int(misses[winner][j]))
            chosen_names.append(winner)
        selections.append({
            "select_at_idx": idx,
            "lookback": [idx - lookback, idx],
            "winner": winner,
            "lock_until_idx": end,
        })
        idx = end
    arr = np.array(chosen_misses)
    return {
        "lookback": lookback,
        "lock_k": lock_k,
        "periods_evaluated": int(len(arr)),
        "mean_miss": float(arr.mean()),
        "std_miss": float(arr.std()),
        "miss_le_4_rate": float((arr <= 4).mean()),
        "miss_le_3_rate": float((arr <= 3).mean()),
        "n_switches": int(sum(1 for i in range(1, len(chosen_names)) if chosen_names[i] != chosen_names[i-1])),
        "selections_sample": selections[:5] + selections[-5:],
        "winner_counts": {n: int(chosen_names.count(n)) for n in set(chosen_names)},
    }


def evaluate_fixed(misses: dict[str, np.ndarray], name: str, eval_start: int, eval_end: int) -> dict:
    arr = misses[name][eval_start:eval_end]
    return {
        "predictor": name,
        "periods_evaluated": int(len(arr)),
        "mean_miss": float(arr.mean()),
        "std_miss": float(arr.std()),
        "miss_le_4_rate": float((arr <= 4).mean()),
    }


def paired_bootstrap(
    method_arr: np.ndarray,
    baseline_arr: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict:
    """one-sided: P(method_mean_miss >= baseline_mean_miss under resampling)."""
    diff = method_arr - baseline_arr
    n = len(diff)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        sample = rng.integers(0, n, n)
        boot_means[b] = diff[sample].mean()
    return {
        "observed_mean_diff": float(diff.mean()),
        "bootstrap_ci_95": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
        "p_method_not_better_than_baseline": float((boot_means >= 0).mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--eval-window", type=int, default=500)
    parser.add_argument("--lock-k-list", type=str, default="1,3,5,10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="reports/stage66_short_window_persistence")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = load_config()
    rows = PredictDataRepository(cfg.paths.predict_data).rows()
    history_rows = [r for r in rows if r.get("numbers")]
    draws = [set(int(n) for n in r["numbers"]) for r in history_rows]
    n = len(draws)
    print(f"[stage66] total history = {n} periods")

    print(f"[stage66] precomputing miss matrix for {n} periods × {len(PREDICTORS)+1} predictors ...")
    misses = precompute_misses(draws, rng)
    print(f"[stage66] miss matrix ready")

    eval_end = n
    eval_start = max(args.lookback, n - args.eval_window)
    print(f"[stage66] eval window: idx [{eval_start}, {eval_end}), {eval_end - eval_start} periods")
    print(f"[stage66] lookback = {args.lookback}")

    lock_k_list = [int(x) for x in args.lock_k_list.split(",")]
    rolling_results: list[dict] = []
    rolling_arrs: dict[int, np.ndarray] = {}
    for lock_k in lock_k_list:
        res = evaluate_rolling(misses, eval_start, eval_end, args.lookback, lock_k)
        # rebuild miss array aligned to eval window for bootstrap
        arr = np.zeros(eval_end - eval_start, dtype=np.int32)
        idx = eval_start
        while idx < eval_end:
            winner = rolling_best_select(misses, idx, args.lookback)
            end = min(idx + lock_k, eval_end)
            for j in range(idx, end):
                arr[j - eval_start] = misses[winner][j]
            idx = end
        rolling_arrs[lock_k] = arr
        rolling_results.append(res)
        print(f"  rolling lookback={args.lookback} lock_k={lock_k}: mean_miss={res['mean_miss']:.3f}, switches={res['n_switches']}, miss<=4={res['miss_le_4_rate']:.1%}")

    fixed_results: list[dict] = []
    for name in list(PREDICTORS) + ["random_kill"]:
        fixed_results.append(evaluate_fixed(misses, name, eval_start, eval_end))
    fixed_results.sort(key=lambda r: r["mean_miss"])
    print(f"[stage66] fixed-method ranking:")
    for r in fixed_results:
        print(f"  {r['predictor']:<18} mean_miss={r['mean_miss']:.3f}")

    random_arr = misses["random_kill"][eval_start:eval_end]
    best_fixed = fixed_results[0]
    best_fixed_arr = misses[best_fixed["predictor"]][eval_start:eval_end]

    bootstrap = {}
    for lock_k, arr in rolling_arrs.items():
        bootstrap[f"rolling_lock{lock_k}_vs_random"] = paired_bootstrap(arr, random_arr, 2000, rng)
        bootstrap[f"rolling_lock{lock_k}_vs_best_fixed_{best_fixed['predictor']}"] = paired_bootstrap(arr, best_fixed_arr, 2000, rng)

    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": "stage66_short_window_persistence",
        "config": {
            "lookback": args.lookback,
            "eval_window_periods": eval_end - eval_start,
            "lock_k_list": lock_k_list,
            "history_total": n,
        },
        "rolling_results": rolling_results,
        "fixed_results": fixed_results,
        "best_fixed_predictor": best_fixed["predictor"],
        "bootstrap": bootstrap,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {output_dir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
