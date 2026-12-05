"""Stage71: 开奖结构特征 — stationarity / autocorrelation / mean-reversion.

测试 5 个 aggregate 特征:
  sum       = 20 号总和             理论 E=810, σ≈24.7
  odd_cnt   = 奇数个数               理论 E=10, σ≈2.46
  big_cnt   = ≤40 个数 (大数 = 41-80) 理论 E=10, σ≈2.46
  prime_cnt = 质数个数               理论 E=5.75, σ≈2.0
  spread    = max - min             理论 E≈78

三类测试:
  A. Stationarity: 前后两半样本的 KS test (分布是否漂移)
  B. Lag-1 autocorrelation: feature[t] vs feature[t-1] (短期依赖)
  C. Mean reversion: 上期极端偏离 (|z|>1.5σ) 下期是否回归 (paired t-test)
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
from scipy import stats

from co_data_mingpan.config import load_config
from co_data_mingpan.data.repositories import PredictDataRepository

PRIMES = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79}
# 注: 1-80 共 22 个质数 (公众号文章误写 23)


def compute_features(draws: list[set[int]]) -> dict[str, np.ndarray]:
    features = {"sum": [], "odd_cnt": [], "big_cnt": [], "prime_cnt": [], "spread": []}
    for d in draws:
        nums = sorted(d)
        features["sum"].append(sum(nums))
        features["odd_cnt"].append(sum(1 for n in nums if n % 2 == 1))
        features["big_cnt"].append(sum(1 for n in nums if n > 40))
        features["prime_cnt"].append(sum(1 for n in nums if n in PRIMES))
        features["spread"].append(max(nums) - min(nums))
    return {k: np.array(v) for k, v in features.items()}


THEORY = {
    "sum": {"E": 810.0, "sigma": 24.7},
    "odd_cnt": {"E": 10.0, "sigma": 2.46},
    "big_cnt": {"E": 10.0, "sigma": 2.46},
    "prime_cnt": {"E": 20.0 * 22.0 / 80.0, "sigma": 1.76},
    "spread": {"E": None, "sigma": None},
}


def stationarity_ks(arr: np.ndarray) -> dict:
    """KS test: 前后两半样本分布是否相同。"""
    half = len(arr) // 2
    a = arr[:half]
    b = arr[half:]
    ks_stat, p = stats.ks_2samp(a, b)
    return {
        "first_half_mean": float(a.mean()),
        "second_half_mean": float(b.mean()),
        "ks_statistic": float(ks_stat),
        "p_value": float(p),
        "stationary": bool(p > 0.05),
    }


def autocorr_lag1(arr: np.ndarray) -> dict:
    """Lag-1 Pearson autocorrelation + p-value (Fisher z)."""
    a = arr[:-1]
    b = arr[1:]
    r, p = stats.pearsonr(a, b)
    return {
        "lag1_pearson_r": float(r),
        "p_value": float(p),
        "significant": bool(p < 0.05),
    }


def mean_reversion_test(arr: np.ndarray, theory: dict, threshold_sigma: float = 1.5) -> dict:
    """如果 feature[t-1] 远离均值 > threshold σ, feature[t] 是否回归?

    分组: 高端 (z > +threshold) 和低端 (z < -threshold) → 下期均值是否更接近 E?
    """
    if theory["E"] is None:
        E = float(arr.mean())
        sigma = float(arr.std())
    else:
        E = theory["E"]
        sigma = theory["sigma"]
    z = (arr - E) / sigma
    # 上一期极端 → 下一期值
    high_mask = z[:-1] > threshold_sigma
    low_mask = z[:-1] < -threshold_sigma
    next_after_high = arr[1:][high_mask]
    next_after_low = arr[1:][low_mask]
    # H1: next_after_high < E AND next_after_low > E (回归)
    # 用 one-sample t-test 看 next_after_high 是否显著 < E
    result = {"E_used": E, "sigma_used": sigma, "n_high": int(high_mask.sum()), "n_low": int(low_mask.sum())}
    if len(next_after_high) >= 5:
        t_stat, p_two = stats.ttest_1samp(next_after_high, E)
        # one-sided p: testing mean < E
        p_one = p_two / 2 if t_stat < 0 else 1 - p_two / 2
        result["after_high_mean"] = float(next_after_high.mean())
        result["after_high_p_less_than_E"] = float(p_one)
    if len(next_after_low) >= 5:
        t_stat, p_two = stats.ttest_1samp(next_after_low, E)
        p_one = p_two / 2 if t_stat > 0 else 1 - p_two / 2
        result["after_low_mean"] = float(next_after_low.mean())
        result["after_low_p_greater_than_E"] = float(p_one)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/stage71_structure_signals")
    args = parser.parse_args()

    cfg = load_config()
    rows = PredictDataRepository(cfg.paths.predict_data).rows()
    history_rows = [r for r in rows if r.get("numbers")]
    draws = [set(int(n) for n in r["numbers"]) for r in history_rows]
    n = len(draws)
    print(f"[stage71] total history = {n} periods")

    features = compute_features(draws)
    print(f"[stage71] features computed: {list(features.keys())}")

    results: dict[str, dict] = {}
    for name, arr in features.items():
        theory = THEORY[name]
        obs_mean = float(arr.mean())
        obs_std = float(arr.std())
        observed = {
            "mean": obs_mean,
            "std": obs_std,
            "theory_E": theory["E"],
            "theory_sigma": theory["sigma"],
        }
        if theory["E"] is not None:
            # z-test of mean vs theoretical
            se = theory["sigma"] / np.sqrt(n)
            z = (obs_mean - theory["E"]) / se
            observed["z_vs_theory"] = float(z)
            observed["mean_matches_theory"] = bool(abs(z) < 2.0)

        results[name] = {
            "observed": observed,
            "stationarity": stationarity_ks(arr),
            "autocorr": autocorr_lag1(arr),
            "mean_reversion": mean_reversion_test(arr, theory),
        }
        print(f"\n=== {name} ===")
        print(f"  obs mean={obs_mean:.3f} std={obs_std:.3f}  theory E={theory['E']} σ={theory['sigma']}")
        if "z_vs_theory" in observed:
            print(f"  z vs theory mean = {observed['z_vs_theory']:+.2f}σ  matches={observed['mean_matches_theory']}")
        s = results[name]["stationarity"]
        print(f"  stationarity (前后两半 KS): p={s['p_value']:.3f}  stationary={s['stationary']}")
        a = results[name]["autocorr"]
        print(f"  lag-1 autocorr r={a['lag1_pearson_r']:+.4f}  p={a['p_value']:.3f}  sig={a['significant']}")
        mr = results[name]["mean_reversion"]
        if "after_high_mean" in mr:
            print(f"  mean_reversion: high_then_next mean={mr['after_high_mean']:.3f} (E={mr['E_used']:.2f}) p={mr['after_high_p_less_than_E']:.3f}")
        if "after_low_mean" in mr:
            print(f"                  low_then_next  mean={mr['after_low_mean']:.3f} p={mr['after_low_p_greater_than_E']:.3f}")

    output_dir = ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps({
        "stage": "stage71_structure_signals",
        "history_total": n,
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] wrote {output_dir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
