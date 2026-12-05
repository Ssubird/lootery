"""Stage44d — Online Bayesian risk-on/off detector (Phase 4).

Goal: Adapt threshold dynamically using rolling Beta posterior on hit4+ rate.

Setup:
  - For each period t, compute trailing K hit4+ rate as observation
  - Beta posterior: prior Beta(α0, β0); update with observed (n_hit, n_miss)
  - Compute p_lower, p_upper as posterior quantiles
  - Decision rule:
      - if trailing_rate < posterior_lower_quantile(q=0.20) → COLD regime → BET
      - if trailing_rate > posterior_upper_quantile(q=0.80) → HOT regime → ABSTAIN
      - else → NEUTRAL → BET (or partial)

This is data-adaptive: as the historical hit4+ shifts, the quantiles shift.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist


ROOT = Path(__file__).resolve().parents[2]
TICKET_COST = 2.0


def trailing_hit4plus_count(per_period: list[dict], idx: int, k: int) -> tuple[int, int]:
    """Return (n_hit, n_periods) over last k periods up to idx (exclusive)."""
    start = max(0, idx - k)
    win = per_period[start:idx]
    if not win:
        return 0, 0
    n_hit = sum(1 for p in win if p["period_hit4plus"])
    return n_hit, len(win)


def long_history_beta_params(per_period: list[dict], idx: int, max_lookback: int = 240) -> tuple[float, float]:
    """Use long history as prior (max 240 periods before idx)."""
    start = max(0, idx - max_lookback)
    win = per_period[start:idx]
    if not win:
        return 1.0, 1.0
    n_hit = sum(1 for p in win if p["period_hit4plus"])
    n = len(win)
    # Smoothed
    return float(n_hit + 1), float(n - n_hit + 1)


def evaluate_bayesian_strategy(
    per_period: list[dict],
    k_trailing: int = 30,
    cold_quantile: float = 0.20,
    hot_quantile: float = 0.80,
    long_prior_lookback: int = 240,
) -> dict:
    """Bayesian adaptive: cold if trailing < q20, hot if trailing > q80."""
    base_net = base_cost = 0.0
    bay_net = bay_cost = 0.0
    bay_strict_net = bay_strict_cost = 0.0
    n_cold = n_hot = n_neutral = 0
    n_bay_bet = 0
    n_bay_strict_bet = 0
    hit5_bay = hit5_bay_strict = hit5_base = 0
    hit4_bay = hit4_bay_strict = hit4_base = 0

    detail = []
    for i, p in enumerate(per_period):
        actual_h4 = p["period_hit4plus"]
        actual_h5 = p["period_hit5"]
        net = float(p["period_net"])
        cost = float(p["n_tickets"]) * TICKET_COST

        # Compute trailing
        n_hit_k, n_k = trailing_hit4plus_count(per_period, i, k_trailing)
        trailing_rate = (n_hit_k / n_k) if n_k > 0 else None

        # Compute Bayesian posterior using long lookback as prior
        a, b = long_history_beta_params(per_period, i, long_prior_lookback)
        q_low = float(beta_dist.ppf(cold_quantile, a, b)) if a + b > 0 else 0.0
        q_high = float(beta_dist.ppf(hot_quantile, a, b)) if a + b > 0 else 1.0

        regime = "no_data"
        bet_bay = True  # default bet
        bet_bay_strict = False

        if trailing_rate is not None and n_k >= max(5, k_trailing // 2):
            if trailing_rate <= q_low:
                regime = "cold"
                bet_bay = True
                bet_bay_strict = True
                n_cold += 1
            elif trailing_rate >= q_high:
                regime = "hot"
                bet_bay = False
                bet_bay_strict = False
                n_hot += 1
            else:
                regime = "neutral"
                bet_bay = True
                bet_bay_strict = False
                n_neutral += 1

        # baseline always
        base_net += net
        base_cost += cost
        if actual_h4: hit4_base += 1
        if actual_h5: hit5_base += 1

        if bet_bay:
            bay_net += net
            bay_cost += cost
            n_bay_bet += 1
            if actual_h4: hit4_bay += 1
            if actual_h5: hit5_bay += 1
        if bet_bay_strict:
            bay_strict_net += net
            bay_strict_cost += cost
            n_bay_strict_bet += 1
            if actual_h4: hit4_bay_strict += 1
            if actual_h5: hit5_bay_strict += 1

        detail.append({
            "period": p["period"],
            "trailing_rate": trailing_rate,
            "q_low": q_low,
            "q_high": q_high,
            "prior_a": a,
            "prior_b": b,
            "regime": regime,
            "bet_bay": bet_bay,
            "bet_bay_strict": bet_bay_strict,
            "period_hit4plus": actual_h4,
            "period_hit5": actual_h5,
            "period_net": net,
        })

    n_total = len(per_period)
    return {
        "config": {
            "k_trailing": k_trailing,
            "cold_quantile": cold_quantile,
            "hot_quantile": hot_quantile,
            "long_prior_lookback": long_prior_lookback,
        },
        "n_total": n_total,
        "n_cold": n_cold,
        "n_hot": n_hot,
        "n_neutral": n_neutral,
        "baseline_roi": (base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0,
        "baseline_hit5": hit5_base,
        "baseline_hit4plus": hit4_base,
        "bayesian_roi": (bay_net + bay_cost) / bay_cost - 1 if bay_cost > 0 else 0,
        "bayesian_n_bet": n_bay_bet,
        "bayesian_hit5": hit5_bay,
        "bayesian_hit4plus": hit4_bay,
        "bayesian_hit4plus_rate": hit4_bay / n_bay_bet if n_bay_bet else 0,
        "bayesian_strict_roi": (bay_strict_net + bay_strict_cost) / bay_strict_cost - 1 if bay_strict_cost > 0 else 0,
        "bayesian_strict_n_bet": n_bay_strict_bet,
        "bayesian_strict_hit5": hit5_bay_strict,
        "bayesian_strict_hit4plus": hit4_bay_strict,
        "bayesian_strict_hit4plus_rate": hit4_bay_strict / n_bay_strict_bet if n_bay_strict_bet else 0,
        "diff_bay_minus_base": ((bay_net + bay_cost) / bay_cost - 1 if bay_cost > 0 else 0) -
                                ((base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0),
        "diff_strict_minus_base": ((bay_strict_net + bay_strict_cost) / bay_strict_cost - 1 if bay_strict_cost > 0 else 0) -
                                   ((base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0),
        "detail": detail,
    }


def main():
    pp_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44_per_period.json"
    pp = json.loads(pp_path.read_text(encoding="utf-8"))
    print(f"loaded {len(pp)} periods")

    print(f"\n{'K':<5} {'q_cold':<8} {'q_hot':<8} {'n_cold':<7} {'n_hot':<7} {'n_neut':<7} "
          f"{'base_ROI':<10} {'bay_ROI':<10} {'diff_bay':<10} {'strict_ROI':<12} {'diff_strict':<12} {'bay_h4r':<8}")
    print("-" * 130)
    results = []
    for k in [20, 30, 40, 50]:
        for q_low in [0.15, 0.20, 0.25]:
            for q_high in [0.75, 0.80, 0.85]:
                r = evaluate_bayesian_strategy(pp, k_trailing=k, cold_quantile=q_low, hot_quantile=q_high)
                print(
                    f"{k:<5} {q_low:<8} {q_high:<8} {r['n_cold']:<7} {r['n_hot']:<7} {r['n_neutral']:<7} "
                    f"{r['baseline_roi']:<+10.4f} {r['bayesian_roi']:<+10.4f} {r['diff_bay_minus_base']:<+10.4f} "
                    f"{r['bayesian_strict_roi']:<+12.4f} {r['diff_strict_minus_base']:<+12.4f} "
                    f"{r['bayesian_hit4plus_rate']:<8.4f}"
                )
                results.append({
                    "k_trailing": k,
                    "cold_quantile": q_low,
                    "hot_quantile": q_high,
                    "n_cold": r["n_cold"],
                    "n_hot": r["n_hot"],
                    "n_neutral": r["n_neutral"],
                    "baseline_roi": r["baseline_roi"],
                    "bayesian_roi": r["bayesian_roi"],
                    "diff_bay_minus_base": r["diff_bay_minus_base"],
                    "bayesian_n_bet": r["bayesian_n_bet"],
                    "bayesian_hit4plus_rate": r["bayesian_hit4plus_rate"],
                    "bayesian_strict_roi": r["bayesian_strict_roi"],
                    "diff_strict_minus_base": r["diff_strict_minus_base"],
                    "bayesian_strict_n_bet": r["bayesian_strict_n_bet"],
                    "bayesian_strict_hit4plus_rate": r["bayesian_strict_hit4plus_rate"],
                    "bayesian_hit5": r["bayesian_hit5"],
                    "bayesian_strict_hit5": r["bayesian_strict_hit5"],
                })

    # Best config
    valid = [r for r in results if r["bayesian_n_bet"] > 50]
    if valid:
        best = max(valid, key=lambda r: r["diff_bay_minus_base"])
        print(f"\n=== Best config (n_bet >= 50): ===")
        print(json.dumps(best, indent=2))

    out_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44d_bayesian.json"
    out_path.write_text(json.dumps({
        "results": results,
        "best_config": best if valid else None,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
