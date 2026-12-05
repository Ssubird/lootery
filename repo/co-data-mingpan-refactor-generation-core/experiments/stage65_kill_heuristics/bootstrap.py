"""Paired bootstrap significance test for stage65 kill predictors.

Test: tail_kill 在 last 180 期 +1.46σ 是真信号还是 sampling noise?
Method: 对每期同时计算 tail_kill_miss 和 random_kill_miss, 配对差值 1000 次
bootstrap, 估 p-value (one-sided: tail_kill_miss < random_kill_miss)。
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

N_BOOTSTRAP = 2000


def random_kill(rng: np.random.Generator) -> list[int]:
    return rng.choice(KENO_RANGE, size=KILL_SIZE, replace=False).tolist()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--last-n", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="reports/stage65_kill_heuristics/bootstrap.json")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cfg = load_config()
    rows = PredictDataRepository(cfg.paths.predict_data).rows()
    history_rows = [r for r in rows if r.get("numbers")]
    draws = [set(int(n) for n in r["numbers"]) for r in history_rows]
    total = len(draws)
    start = max(0, total - args.last_n)
    print(f"[bootstrap] eval window: last {total - start} periods")

    methods = {
        "hot_kill": lambda i: hot_kill(draws[:i]),
        "cold_kill": lambda i: cold_kill(draws[:i]),
        "tail_kill": lambda i: tail_kill(draws[:i]),
        "prime_kill": lambda i: prime_kill(draws[:i]),
        "row_col_kill": lambda i: row_col_kill(draws[:i]),
        "dispersion_kill": lambda i: dispersion_kill(draws[:i]),
        "sum_pair_kill": lambda i: sum_pair_kill(draws[:i]),
    }
    # collect per-period miss counts for each method & a paired random baseline
    per_period: dict[str, list[int]] = {name: [] for name in methods}
    per_period["random_kill"] = []
    for idx in range(start, total):
        actual = draws[idx]
        for name, fn in methods.items():
            per_period[name].append(len(set(fn(idx)) & actual))
        per_period["random_kill"].append(len(set(random_kill(rng)) & actual))

    n = total - start
    bootstrap_results = {}
    for name in methods:
        method_arr = np.array(per_period[name])
        random_arr = np.array(per_period["random_kill"])
        diff = method_arr - random_arr  # negative = method better
        observed_mean_diff = float(diff.mean())
        # one-sided bootstrap: P(mean_diff >= 0 under H0: same distribution)
        boot_means = np.empty(N_BOOTSTRAP, dtype=np.float64)
        for b in range(N_BOOTSTRAP):
            idx_sample = rng.integers(0, n, n)
            boot_means[b] = diff[idx_sample].mean()
        # p-value: how often the bootstrap mean is >= 0
        # (i.e. how likely H0 'method not better than random' is consistent with observed data)
        p_one_sided = float((boot_means >= 0).mean())
        bootstrap_results[name] = {
            "observed_mean_diff": observed_mean_diff,
            "bootstrap_mean_of_means": float(boot_means.mean()),
            "bootstrap_ci_95": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
            "p_value_one_sided_method_not_better": p_one_sided,
            "verdict": (
                "🟢 显著优于随机 (p < 0.05)" if p_one_sided < 0.05
                else "🟡 边缘信号 (p < 0.20)" if p_one_sided < 0.20
                else "⚪ 与随机无显著差异 (p >= 0.20)"
            ),
        }
        print(f"  {name:<18} mean_diff={observed_mean_diff:+.3f}  p_value={p_one_sided:.3f}  {bootstrap_results[name]['verdict']}")

    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "eval_window": n,
        "bootstrap_iterations": N_BOOTSTRAP,
        "results": bootstrap_results,
    }
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
