"""Stage44e — Walk-forward OOS test for K=30 mean-reversion strategy.

Phase 4b 关键诚实性检查：Phase 2/3 的阈值 (cold≤0.10, hot≥0.25) 是在 full 240 期上 sweep 出来的，
所以可能 in-sample 过拟合。

Walk-forward 设计：
  - Train: 第一个 120 期，sweep (thresh_cold, thresh_hot) 找最优
  - Test: 剩 120 期，应用 best thresholds OOS
  - 然后 expand window：用前 150 期训，剩 90 期测；前 180 期训，剩 60 期测
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TICKET_COST = 2.0


def trailing_hit4plus_rate(per_period: list[dict], idx: int, k: int) -> float | None:
    start = max(0, idx - k)
    win = per_period[start:idx]
    if len(win) < k:
        return None
    n_hit = sum(1 for p in win if p["period_hit4plus"])
    return n_hit / len(win)


def apply_strategy(
    per_period: list[dict],
    k_trailing: int,
    thresh_cold: float,
    thresh_hot: float,
) -> tuple[float, float, int, int, int]:
    """Returns (baseline_roi, reversion_roi, n_bet, n_hit5, n_hit4plus_in_bet)."""
    base_net = base_cost = 0.0
    rev_net = rev_cost = 0.0
    n_bet = 0
    n_hit5 = n_hit4 = 0
    for i, p in enumerate(per_period):
        rate = trailing_hit4plus_rate(per_period, i, k_trailing)
        net = float(p["period_net"])
        cost = float(p["n_tickets"]) * TICKET_COST
        base_net += net
        base_cost += cost
        if rate is None:
            # No trailing yet - default to bet (matches baseline)
            rev_net += net
            rev_cost += cost
            n_bet += 1
            if p["period_hit5"]: n_hit5 += 1
            if p["period_hit4plus"]: n_hit4 += 1
        elif rate <= thresh_cold or (thresh_cold < rate < thresh_hot):
            rev_net += net
            rev_cost += cost
            n_bet += 1
            if p["period_hit5"]: n_hit5 += 1
            if p["period_hit4plus"]: n_hit4 += 1
    base_roi = (base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0
    rev_roi = (rev_net + rev_cost) / rev_cost - 1 if rev_cost > 0 else 0
    return base_roi, rev_roi, n_bet, n_hit5, n_hit4


def best_thresholds_on_train(train: list[dict], k_trailing: int) -> tuple[float, float, float]:
    """Sweep cold/hot on training portion; return (best_cold, best_hot, best_diff)."""
    best = None
    for tc in [0.05, 0.08, 0.10, 0.12, 0.15, 0.18]:
        for th in [0.20, 0.22, 0.25, 0.28, 0.30]:
            if th <= tc:
                continue
            base_roi, rev_roi, n_bet, _, _ = apply_strategy(train, k_trailing, tc, th)
            diff = rev_roi - base_roi
            if n_bet < 20:
                continue
            if best is None or diff > best[2]:
                best = (tc, th, diff, base_roi, rev_roi, n_bet)
    return best


def walk_forward(pp: list[dict], train_size: int, k_trailing: int = 30) -> dict:
    train = pp[:train_size]
    test = pp[train_size:]
    if len(test) < 10:
        return {"verdict": "test_too_small"}

    bt = best_thresholds_on_train(train, k_trailing)
    if bt is None:
        return {"verdict": "no_train_signal"}
    tc, th, train_diff, train_base_roi, train_rev_roi, train_n_bet = bt
    # Apply to test
    base_roi, rev_roi, n_bet, n_hit5, n_hit4 = apply_strategy(test, k_trailing, tc, th)

    return {
        "train_size": train_size,
        "test_size": len(test),
        "best_cold": tc,
        "best_hot": th,
        "train": {
            "base_roi": train_base_roi,
            "rev_roi": train_rev_roi,
            "diff": train_diff,
            "n_bet": train_n_bet,
        },
        "test_oos": {
            "base_roi": base_roi,
            "rev_roi": rev_roi,
            "diff": rev_roi - base_roi,
            "n_bet": n_bet,
            "n_hit5": n_hit5,
            "n_hit4plus_in_bet": n_hit4,
            "abstain_count": len(test) - n_bet,
        },
    }


def expanding_window_walk_forward(pp: list[dict], k_trailing: int = 30,
                                  step: int = 30, min_train: int = 90) -> list[dict]:
    """Expand training window from min_train, retrain every `step` periods."""
    results = []
    n = len(pp)
    train_end = min_train
    while train_end < n - 5:
        res = walk_forward(pp[:train_end + step + 1], train_size=train_end, k_trailing=k_trailing)
        # But the above walk_forward uses pp from full, not slice. Override:
        # We want: train on pp[:train_end], test on pp[train_end:train_end+step]
        train = pp[:train_end]
        test = pp[train_end:train_end + step]
        if len(test) < 5:
            break
        bt = best_thresholds_on_train(train, k_trailing)
        if bt is None:
            train_end += step
            continue
        tc, th, train_diff, train_base_roi, train_rev_roi, train_n_bet = bt
        base_roi, rev_roi, n_bet, n_hit5, n_hit4 = apply_strategy(test, k_trailing, tc, th)
        results.append({
            "train_end_period": pp[train_end - 1]["period"] if train_end > 0 else None,
            "test_start_period": test[0]["period"],
            "test_end_period": test[-1]["period"],
            "train_size": train_end,
            "test_size": len(test),
            "best_cold": tc,
            "best_hot": th,
            "train_diff": train_diff,
            "test_diff": rev_roi - base_roi,
            "test_base_roi": base_roi,
            "test_rev_roi": rev_roi,
            "test_n_bet": n_bet,
            "test_n_hit5": n_hit5,
            "test_n_hit4plus": n_hit4,
        })
        train_end += step
    return results


def main():
    pp_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44_per_period.json"
    pp = json.loads(pp_path.read_text(encoding="utf-8"))
    print(f"loaded {len(pp)} periods")

    # Three split sizes
    print(f"\n=== Single split walk-forward ===")
    print(f"{'train':<8} {'test':<8} {'cold':<6} {'hot':<6} {'tr_base':<10} {'tr_rev':<10} {'tr_diff':<10} "
          f"{'te_base':<10} {'te_rev':<10} {'te_diff':<10} {'n_bet':<6} {'h5':<4}")
    print("-" * 130)
    single_results = []
    for ts in [60, 90, 120, 150, 180]:
        res = walk_forward(pp, train_size=ts, k_trailing=30)
        if res.get("verdict"):
            print(f"{ts:<8} verdict={res['verdict']}")
            continue
        print(
            f"{res['train_size']:<8} {res['test_size']:<8} "
            f"{res['best_cold']:<6.2f} {res['best_hot']:<6.2f} "
            f"{res['train']['base_roi']:<+10.4f} {res['train']['rev_roi']:<+10.4f} {res['train']['diff']:<+10.4f} "
            f"{res['test_oos']['base_roi']:<+10.4f} {res['test_oos']['rev_roi']:<+10.4f} {res['test_oos']['diff']:<+10.4f} "
            f"{res['test_oos']['n_bet']:<6} {res['test_oos']['n_hit5']:<4}"
        )
        single_results.append(res)

    print(f"\n=== Expanding window walk-forward (k=30) ===")
    expanding = expanding_window_walk_forward(pp, k_trailing=30, step=30, min_train=90)
    print(f"{'train_size':<11} {'test_period':<24} {'cold':<6} {'hot':<6} {'tr_diff':<10} "
          f"{'te_base':<10} {'te_rev':<10} {'te_diff':<10} {'n_bet':<6} {'h5':<4}")
    print("-" * 130)
    for r in expanding:
        print(
            f"{r['train_size']:<11} [{r['test_start_period']}-{r['test_end_period']}] "
            f"{r['best_cold']:<6.2f} {r['best_hot']:<6.2f} "
            f"{r['train_diff']:<+10.4f} {r['test_base_roi']:<+10.4f} {r['test_rev_roi']:<+10.4f} "
            f"{r['test_diff']:<+10.4f} {r['test_n_bet']:<6} {r['test_n_hit5']:<4}"
        )

    test_diffs = [r["test_diff"] for r in expanding]
    print(f"\n=== Walk-forward summary ===")
    print(f"  n_folds: {len(expanding)}")
    print(f"  test_diff mean: {np.mean(test_diffs):+.4f}, std: {np.std(test_diffs):.4f}")
    print(f"  test_diff median: {np.median(test_diffs):+.4f}")
    print(f"  n_folds_positive_diff: {sum(1 for d in test_diffs if d > 0)}/{len(expanding)}")
    print(f"  test_diff min/max: {min(test_diffs):+.4f} / {max(test_diffs):+.4f}")

    # Verdict
    n_pos = sum(1 for d in test_diffs if d > 0)
    mean_diff = float(np.mean(test_diffs))
    if mean_diff > 0.1 and n_pos / len(expanding) >= 0.6:
        verdict = "robust_OOS_signal"
    elif mean_diff > 0:
        verdict = "marginal_OOS_signal"
    else:
        verdict = "OOS_overfit_in_sample"

    out = {
        "k_trailing": 30,
        "single_splits": single_results,
        "expanding_window": expanding,
        "summary": {
            "n_folds": len(expanding),
            "test_diff_mean": float(np.mean(test_diffs)),
            "test_diff_std": float(np.std(test_diffs)),
            "test_diff_median": float(np.median(test_diffs)),
            "n_folds_positive": int(sum(1 for d in test_diffs if d > 0)),
            "verdict": verdict,
        },
    }
    print(f"\nVerdict: {verdict}")

    out_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44e_walkforward.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
