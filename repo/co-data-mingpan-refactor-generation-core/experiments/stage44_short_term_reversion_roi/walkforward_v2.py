"""Stage44f — Robust walk-forward with 60-period test blocks."""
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
    per_period_all: list[dict],
    test_indices: list[int],
    k_trailing: int,
    thresh_cold: float,
    thresh_hot: float,
) -> dict:
    """Apply strategy on a slice of per_period_all defined by test_indices,
    but compute trailing using per_period_all (full history) up to each test idx.
    This is realistic: at test time you have access to all prior periods."""
    base_net = base_cost = 0.0
    rev_net = rev_cost = 0.0
    n_bet = 0
    n_hit5 = n_hit4_in_bet = 0
    n_abstain = 0
    rate_distribution = []
    for idx in test_indices:
        p = per_period_all[idx]
        rate = trailing_hit4plus_rate(per_period_all, idx, k_trailing)
        rate_distribution.append(rate)
        net = float(p["period_net"])
        cost = float(p["n_tickets"]) * TICKET_COST
        base_net += net
        base_cost += cost
        if rate is None:
            rev_net += net
            rev_cost += cost
            n_bet += 1
            if p["period_hit5"]: n_hit5 += 1
            if p["period_hit4plus"]: n_hit4_in_bet += 1
        elif rate >= thresh_hot:
            n_abstain += 1  # don't bet
        else:
            rev_net += net
            rev_cost += cost
            n_bet += 1
            if p["period_hit5"]: n_hit5 += 1
            if p["period_hit4plus"]: n_hit4_in_bet += 1

    base_roi = (base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0
    rev_roi = (rev_net + rev_cost) / rev_cost - 1 if rev_cost > 0 else 0
    return {
        "base_roi": base_roi,
        "rev_roi": rev_roi,
        "diff": rev_roi - base_roi,
        "n_bet": n_bet,
        "n_abstain": n_abstain,
        "n_hit5_in_bet": n_hit5,
        "n_hit4plus_in_bet": n_hit4_in_bet,
        "abstain_rate": n_abstain / len(test_indices) if test_indices else 0,
        "trailing_rate_p25": float(np.percentile([r for r in rate_distribution if r is not None], 25)) if any(r is not None for r in rate_distribution) else None,
        "trailing_rate_p50": float(np.percentile([r for r in rate_distribution if r is not None], 50)) if any(r is not None for r in rate_distribution) else None,
        "trailing_rate_p75": float(np.percentile([r for r in rate_distribution if r is not None], 75)) if any(r is not None for r in rate_distribution) else None,
    }


def find_best_thresh_on_train(
    per_period_all: list[dict], train_indices: list[int], k_trailing: int,
) -> tuple[float, float, float]:
    """Sweep on training portion."""
    best = None
    for tc in [0.05, 0.08, 0.10, 0.12, 0.15, 0.18]:
        for th in [0.20, 0.22, 0.25, 0.28, 0.30]:
            if th <= tc:
                continue
            r = apply_strategy(per_period_all, train_indices, k_trailing, tc, th)
            if r["n_bet"] < 30:
                continue
            if best is None or r["diff"] > best["diff"]:
                best = {
                    "thresh_cold": tc,
                    "thresh_hot": th,
                    "diff": r["diff"],
                    "rev_roi": r["rev_roi"],
                    "base_roi": r["base_roi"],
                    "n_bet": r["n_bet"],
                }
    return best


def walk_forward_v2(pp: list[dict], k_trailing: int, train_size: int, test_size: int) -> list[dict]:
    """Rolling: train on [0:train_size], test on next test_size; slide by test_size."""
    n = len(pp)
    results = []
    t = train_size
    while t + test_size <= n:
        train_idx = list(range(t))
        test_idx = list(range(t, t + test_size))
        best = find_best_thresh_on_train(pp, train_idx, k_trailing)
        if best is None:
            t += test_size
            continue
        oos = apply_strategy(pp, test_idx, k_trailing, best["thresh_cold"], best["thresh_hot"])
        results.append({
            "train_end_idx": t,
            "test_start_period": pp[test_idx[0]]["period"],
            "test_end_period": pp[test_idx[-1]]["period"],
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "best_cold": best["thresh_cold"],
            "best_hot": best["thresh_hot"],
            "train_diff": best["diff"],
            "train_rev_roi": best["rev_roi"],
            "train_base_roi": best["base_roi"],
            "test_diff": oos["diff"],
            "test_base_roi": oos["base_roi"],
            "test_rev_roi": oos["rev_roi"],
            "test_n_bet": oos["n_bet"],
            "test_n_abstain": oos["n_abstain"],
            "test_n_hit5": oos["n_hit5_in_bet"],
            "test_n_hit4plus": oos["n_hit4plus_in_bet"],
            "test_trailing_rate_p50": oos["trailing_rate_p50"],
            "test_trailing_rate_p75": oos["trailing_rate_p75"],
        })
        t += test_size
    return results


def main():
    pp_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44_per_period.json"
    pp = json.loads(pp_path.read_text(encoding="utf-8"))
    print(f"loaded {len(pp)} periods")

    out = {}

    for train_size, test_size in [(120, 60), (120, 30), (90, 60), (150, 60)]:
        print(f"\n=== Walk-forward: train={train_size}, test={test_size}, K=30 ===")
        results = walk_forward_v2(pp, k_trailing=30, train_size=train_size, test_size=test_size)
        if not results:
            print("(no folds)")
            continue
        print(f"{'fold':<6} {'test_range':<24} {'cold':<6} {'hot':<6} {'tr_diff':<10} {'te_base':<10} "
              f"{'te_rev':<10} {'te_diff':<10} {'abst':<6} {'n_h5':<5} {'rate_med':<10} {'rate_p75':<10}")
        print("-" * 140)
        diffs = []
        for i, r in enumerate(results):
            print(
                f"{i+1:<6} [{r['test_start_period']}-{r['test_end_period']}] {r['best_cold']:<6.2f} {r['best_hot']:<6.2f} "
                f"{r['train_diff']:<+10.4f} {r['test_base_roi']:<+10.4f} {r['test_rev_roi']:<+10.4f} "
                f"{r['test_diff']:<+10.4f} {r['test_n_abstain']:<6} {r['test_n_hit5']:<5} "
                f"{(r['test_trailing_rate_p50'] or 0):<10.4f} {(r['test_trailing_rate_p75'] or 0):<10.4f}"
            )
            diffs.append(r["test_diff"])
        mean_diff = np.mean(diffs)
        n_pos = sum(1 for d in diffs if d > 0)
        print(f"  Summary: mean_diff={mean_diff:+.4f}, n_pos={n_pos}/{len(diffs)}, median={np.median(diffs):+.4f}")
        out[f"train{train_size}_test{test_size}"] = {
            "folds": results,
            "mean_diff": float(mean_diff),
            "n_positive": int(n_pos),
            "n_folds": len(diffs),
        }

    # Now also K sweep walk-forward
    print(f"\n=== K_trailing sweep (train=120, test=60) ===")
    print(f"{'K':<5} {'mean_diff':<12} {'n_pos':<8} {'mean_te_base':<14} {'mean_te_rev':<14}")
    for k in [15, 20, 25, 30, 35, 40, 50]:
        results = walk_forward_v2(pp, k_trailing=k, train_size=120, test_size=60)
        if not results:
            print(f"{k:<5} (none)")
            continue
        diffs = [r["test_diff"] for r in results]
        mean_tb = np.mean([r["test_base_roi"] for r in results])
        mean_tr = np.mean([r["test_rev_roi"] for r in results])
        n_pos = sum(1 for d in diffs if d > 0)
        print(f"{k:<5} {np.mean(diffs):<+12.4f} {n_pos}/{len(diffs):<6} {mean_tb:<+14.4f} {mean_tr:<+14.4f}")
        out[f"k{k}_train120_test60"] = {
            "mean_diff": float(np.mean(diffs)),
            "n_positive": int(n_pos),
            "n_folds": len(diffs),
            "mean_test_base_roi": float(mean_tb),
            "mean_test_rev_roi": float(mean_tr),
        }

    out_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44f_walkforward_v2.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
