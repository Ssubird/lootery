"""Stage42b — Rolling walk-forward + paired bootstrap on Stage42 HGBT model.

Stage42 v74 报告 single-fold (60/40 split) test lift_top_decile = 1.43×
（n_top=96, top hit4 rate 0.0833 vs overall 0.0583）。

Stage44 经验：single fold/2 folds 极易被 chance 解释。本验证：
  1. Rolling walk-forward: train_size=120 periods, test_size=30 periods,
     滑动每 30 期一个 fold，覆盖 240 期 verifier_report 全部
  2. 每 fold: re-train HGBT，在 test 上算 lift_top_decile
  3. Paired bootstrap: 在所有 fold 的 (top_decile_hits, baseline_hits)
     pair 上 block-resample，测 mean_lift 90% CI 和 p-value
  4. 输出 stage42b_oos_validate.json + .log
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "stage42_set_ticket_model" / "run.py"
spec = importlib.util.spec_from_file_location("stage42_run", EXP)
stage42 = importlib.util.module_from_spec(spec)
sys.modules["stage42_run"] = stage42
spec.loader.exec_module(stage42)

OUT_DIR = ROOT / "reports" / "experiments" / "v77_stage42b_oos_validate_20260520"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rolling_walk_forward(
    decisions: list[dict], history: list[tuple[str, set[int]]],
    train_size: int, test_size: int,
    n_estimators: int = 200, learning_rate: float = 0.05, max_depth: int = 4,
) -> list[dict]:
    """Sliding window: train on periods [t-train_size:t], test on [t:t+test_size]."""
    config_obj = stage42.Stage42Config(
        history_path=Path(),
        base_report_path=Path(),
        output_dir=Path(),
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
    )
    X, y, periods = stage42._build_dataset(decisions, history)
    if len(X) == 0:
        return []
    unique_periods = sorted({p for p in periods}, key=lambda p: int(p))
    n_periods = len(unique_periods)
    folds = []
    t = train_size
    while t + test_size <= n_periods:
        train_periods = set(unique_periods[t - train_size:t])
        test_periods = set(unique_periods[t:t + test_size])
        train_mask = np.array([p in train_periods for p in periods])
        test_mask = np.array([p in test_periods for p in periods])
        if train_mask.sum() < 50 or test_mask.sum() < 10:
            t += test_size
            continue
        clf = stage42._train_hgbt(X[train_mask], y[train_mask], config_obj)
        ev = stage42._evaluate(clf, X[test_mask], y[test_mask], [p for p, m in zip(periods, test_mask) if m])
        folds.append({
            "test_start_period": min(test_periods, key=lambda p: int(p)),
            "test_end_period": max(test_periods, key=lambda p: int(p)),
            "train_n_periods": len(train_periods),
            "test_n_periods": len(test_periods),
            **ev,
        })
        t += test_size
    return folds


def paired_bootstrap_lift(folds: list[dict], n_boot: int = 5000, seed: int = 42) -> dict:
    """Bootstrap-resample the folds (each fold's overall_hit4_rate vs
    top_decile_hit4_rate), compute mean_lift on each bootstrap sample."""
    if not folds:
        return {"verdict": "no_folds"}
    rng = np.random.default_rng(seed)
    base = np.array([f["overall_hit4_rate"] for f in folds])
    top = np.array([f["top_decile_hit4_rate"] for f in folds])
    n = len(folds)
    boot_lifts = []
    boot_diffs = []  # absolute hit-rate diff
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample_base = base[idx]
        sample_top = top[idx]
        # weighted mean by n_top? For now equal-weight.
        sample_base_mean = sample_base.mean()
        sample_top_mean = sample_top.mean()
        lift = sample_top_mean / sample_base_mean if sample_base_mean > 0 else 0
        boot_lifts.append(lift)
        boot_diffs.append(sample_top_mean - sample_base_mean)
    boot_lifts = np.array(boot_lifts)
    boot_diffs = np.array(boot_diffs)
    return {
        "n_folds": n,
        "mean_top_hit4_rate": float(top.mean()),
        "mean_base_hit4_rate": float(base.mean()),
        "observed_lift": float(top.mean() / base.mean()) if base.mean() > 0 else 0,
        "lift_p05": float(np.percentile(boot_lifts, 5)),
        "lift_p50": float(np.percentile(boot_lifts, 50)),
        "lift_p95": float(np.percentile(boot_lifts, 95)),
        "diff_p05": float(np.percentile(boot_diffs, 5)),
        "diff_p50": float(np.percentile(boot_diffs, 50)),
        "diff_p95": float(np.percentile(boot_diffs, 95)),
        "p_value_one_sided_lift_gt_1": float((boot_lifts <= 1.0).mean()),
        "p_value_one_sided_diff_gt_0": float((boot_diffs <= 0).mean()),
    }


def main():
    history_path = ROOT / "data" / "raw" / "keno8_history.json"
    base_report_path = ROOT / "reports" / "experiments" / "v67_stage39_expanded_ticket_verifier_20260520" / "stage39_report.json"

    print(f"loading history & decisions...")
    history = stage42._load_history_asc(history_path)
    decisions = stage42._load_decisions(base_report_path)
    print(f"  history: {len(history)} periods, decisions: {len(decisions)} periods")

    configs = [
        ("train=120, test=30", 120, 30),
        ("train=120, test=20", 120, 20),
        ("train=90, test=30", 90, 30),
        ("train=150, test=30", 150, 30),
    ]

    results = {}
    for label, ts, tes in configs:
        print(f"\n========== Rolling walk-forward: {label} ==========")
        folds = rolling_walk_forward(decisions, history, train_size=ts, test_size=tes)
        if not folds:
            print("  no folds")
            continue
        print(f"{'fold':<5} {'test_range':<22} {'n_test':<7} {'n_top':<6} "
              f"{'base':<8} {'top':<8} {'lift':<8} {'thresh':<8}")
        print("-" * 90)
        for i, f in enumerate(folds):
            print(f"{i+1:<5} [{f['test_start_period']}-{f['test_end_period']}] "
                  f"{f['n_test']:<7} {f['n_top']:<6} "
                  f"{f['overall_hit4_rate']:<8.4f} {f['top_decile_hit4_rate']:<8.4f} "
                  f"{f['lift_top_decile']:<8.4f} {f['threshold']:<8.4f}")
        # Stats
        lifts = [f["lift_top_decile"] for f in folds]
        n_pos = sum(1 for l in lifts if l > 1.0)
        n_strong = sum(1 for l in lifts if l > 1.1)
        print(f"  n_folds={len(folds)}, lift mean={np.mean(lifts):.3f}, median={np.median(lifts):.3f}")
        print(f"  n_lift_gt_1.0={n_pos}/{len(folds)}, n_lift_gt_1.1={n_strong}/{len(folds)}")
        # Bootstrap
        pb = paired_bootstrap_lift(folds)
        print(f"  bootstrap: observed lift={pb['observed_lift']:.3f}, "
              f"90% CI=[{pb['lift_p05']:.3f}, {pb['lift_p95']:.3f}]")
        print(f"  p(lift<=1.0)={pb['p_value_one_sided_lift_gt_1']:.4f}, "
              f"p(diff<=0)={pb['p_value_one_sided_diff_gt_0']:.4f}")
        results[label] = {
            "folds": folds,
            "lift_mean": float(np.mean(lifts)),
            "lift_median": float(np.median(lifts)),
            "n_pos_lift": n_pos,
            "n_strong_lift": n_strong,
            "bootstrap": pb,
        }

    # Verdict
    print("\n========== SUMMARY ==========")
    print(f"{'config':<22} {'n_folds':<10} {'mean_lift':<12} {'n_pos':<10} {'p(L<=1)':<10}")
    print("-" * 80)
    for label, r in results.items():
        print(f"{label:<22} {len(r['folds']):<10} {r['lift_mean']:<12.3f} "
              f"{r['n_pos_lift']}/{len(r['folds']):<8} {r['bootstrap']['p_value_one_sided_lift_gt_1']:<10.4f}")

    # Final verdict
    p120_30 = results.get("train=120, test=30", {}).get("bootstrap", {})
    if p120_30 and p120_30.get("p_value_one_sided_lift_gt_1", 1.0) < 0.10:
        n_pos = results["train=120, test=30"]["n_pos_lift"]
        n_total = len(results["train=120, test=30"]["folds"])
        if n_pos / n_total >= 0.6:
            verdict = "stage42_OOS_robust"
        else:
            verdict = "stage42_OOS_marginal"
    else:
        verdict = "stage42_OOS_unconfirmed"
    print(f"\nVerdict: {verdict}")

    out_path = OUT_DIR / "stage42b_oos_validate.json"
    out_path.write_text(json.dumps({
        "config_results": results,
        "verdict": verdict,
        "decision_source": "v67_stage39_expanded_ticket_verifier_20260520",
        "history_periods": len(history),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
