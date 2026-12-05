"""Stage44c — Sub-window stability check (240 split into 4×60).

Phase 5 目标：K=30 mean-reversion 信号在每个 60-period sub-window 都成立吗？
还是仅在某个 regime 强、其他时候消失？
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TICKET_COST = 2.0


def compute_metrics(periods: list[dict]) -> dict:
    """ROI + hit4+ rate for baseline (always) and reversion strategies."""
    base_net = 0.0
    base_cost = 0.0
    rev_net = 0.0
    rev_cost = 0.0
    strict_net = 0.0
    strict_cost = 0.0
    n_hit4_base = 0
    n_hit4_rev = 0
    n_hit4_strict = 0
    n_base = 0
    n_rev = 0
    n_strict = 0
    n_hit5_base = 0
    n_hit5_rev = 0
    for p in periods:
        net = float(p["period_net"])
        cost = float(p["n_tickets"]) * TICKET_COST
        h4 = bool(p["period_hit4plus"])
        h5 = bool(p["period_hit5"])

        base_net += net
        base_cost += cost
        n_base += 1
        if h4: n_hit4_base += 1
        if h5: n_hit5_base += 1

        if bool(p.get("bet_reversion", False)):
            rev_net += net
            rev_cost += cost
            n_rev += 1
            if h4: n_hit4_rev += 1
            if h5: n_hit5_rev += 1
        if bool(p.get("bet_strict", False)):
            strict_net += net
            strict_cost += cost
            n_strict += 1
            if h4: n_hit4_strict += 1

    return {
        "n_periods": n_base,
        "baseline_roi": (base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0.0,
        "baseline_hit4plus_rate": n_hit4_base / n_base if n_base else 0,
        "baseline_hit5_count": n_hit5_base,
        "reversion_roi": (rev_net + rev_cost) / rev_cost - 1 if rev_cost > 0 else 0.0,
        "reversion_n_bet": n_rev,
        "reversion_hit4plus_rate": n_hit4_rev / n_rev if n_rev else 0,
        "reversion_hit5_count": n_hit5_rev,
        "strict_roi": (strict_net + strict_cost) / strict_cost - 1 if strict_cost > 0 else 0.0,
        "strict_n_bet": n_strict,
        "strict_hit4plus_rate": n_hit4_strict / n_strict if n_strict else 0,
        "diff_rev_minus_base": ((rev_net + rev_cost) / rev_cost - 1 if rev_cost > 0 else 0) -
                                ((base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0),
    }


def main():
    pp_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44_per_period.json"
    periods = json.loads(pp_path.read_text(encoding="utf-8"))
    pp = [p for p in periods if p.get("trailing_rate") is not None]
    print(f"n_with_trailing = {len(pp)}")

    # Split into 4 sub-windows (chronological)
    n = len(pp)
    sub_size = n // 4
    out_windows = []
    print(f"\n=== 4-fold sub-window split (chronological) ===\n")
    print(f"{'window':<12} {'n':<5} {'base_ROI':<10} {'rev_ROI':<10} {'diff':<10} "
          f"{'base_h4r':<10} {'rev_h4r':<10} {'n_rev':<6} {'hit5':<6} {'lift':<6}")
    print("-" * 110)
    for i in range(4):
        start = i * sub_size
        end = (i + 1) * sub_size if i < 3 else n
        win = pp[start:end]
        m = compute_metrics(win)
        lift = (m["reversion_hit4plus_rate"] / m["baseline_hit4plus_rate"]) if m["baseline_hit4plus_rate"] > 0 else 0
        label = f"w{i+1} [{win[0]['period']}-{win[-1]['period']}]"
        print(f"{label:<12} {m['n_periods']:<5} {m['baseline_roi']:<+10.4f} {m['reversion_roi']:<+10.4f} "
              f"{m['diff_rev_minus_base']:<+10.4f} {m['baseline_hit4plus_rate']:<10.4f} {m['reversion_hit4plus_rate']:<10.4f} "
              f"{m['reversion_n_bet']:<6} {m['reversion_hit5_count']:<6} {lift:<6.2f}")
        m["window_label"] = label
        m["start_period"] = win[0]["period"]
        m["end_period"] = win[-1]["period"]
        m["lift_hit4plus"] = lift
        out_windows.append(m)

    # Also: 8-fold for finer granularity
    print(f"\n=== 8-fold sub-window split (chronological, ~26 periods each) ===\n")
    print(f"{'window':<12} {'n':<5} {'base_ROI':<10} {'rev_ROI':<10} {'diff':<10} {'base_h4r':<10} {'rev_h4r':<10} {'n_rev':<6} {'lift':<6}")
    print("-" * 100)
    sub_size = n // 8
    out_8fold = []
    for i in range(8):
        start = i * sub_size
        end = (i + 1) * sub_size if i < 7 else n
        win = pp[start:end]
        m = compute_metrics(win)
        lift = (m["reversion_hit4plus_rate"] / m["baseline_hit4plus_rate"]) if m["baseline_hit4plus_rate"] > 0 else 0
        label = f"w{i+1}"
        period_range = f"[{win[0]['period']}-{win[-1]['period']}]"
        print(f"{label:<12} {m['n_periods']:<5} {m['baseline_roi']:<+10.4f} {m['reversion_roi']:<+10.4f} "
              f"{m['diff_rev_minus_base']:<+10.4f} {m['baseline_hit4plus_rate']:<10.4f} {m['reversion_hit4plus_rate']:<10.4f} "
              f"{m['reversion_n_bet']:<6} {lift:<6.2f}  {period_range}")
        m["window_label"] = label
        m["start_period"] = win[0]["period"]
        m["end_period"] = win[-1]["period"]
        m["lift_hit4plus"] = lift
        out_8fold.append(m)

    # Summary stats
    diffs_4 = [w["diff_rev_minus_base"] for w in out_windows]
    diffs_8 = [w["diff_rev_minus_base"] for w in out_8fold]
    lifts_4 = [w["lift_hit4plus"] for w in out_windows if w["lift_hit4plus"] > 0]
    lifts_8 = [w["lift_hit4plus"] for w in out_8fold if w["lift_hit4plus"] > 0]

    print("\n=== Stability summary ===\n")
    print(f"4-fold ROI diff (rev - base): mean={np.mean(diffs_4):+.4f}, std={np.std(diffs_4):.4f}, "
          f"min={min(diffs_4):+.4f}, max={max(diffs_4):+.4f}, n_positive={sum(1 for d in diffs_4 if d > 0)}/4")
    print(f"4-fold hit4+ lift: mean={np.mean(lifts_4):.3f}, std={np.std(lifts_4):.3f}, "
          f"min={min(lifts_4):.3f}, max={max(lifts_4):.3f}")
    print(f"\n8-fold ROI diff (rev - base): mean={np.mean(diffs_8):+.4f}, std={np.std(diffs_8):.4f}, "
          f"min={min(diffs_8):+.4f}, max={max(diffs_8):+.4f}, n_positive={sum(1 for d in diffs_8 if d > 0)}/8")
    print(f"8-fold hit4+ lift: mean={np.mean(lifts_8):.3f}, std={np.std(lifts_8):.3f}, "
          f"min={min(lifts_8):.3f}, max={max(lifts_8):.3f}, n_positive_lift={sum(1 for l in lifts_8 if l > 1.0)}/8")

    out = {
        "k_trailing": 30,
        "thresh_cold": 0.10,
        "thresh_hot": 0.25,
        "fourfold": out_windows,
        "eightfold": out_8fold,
        "summary": {
            "fourfold_diff_mean": float(np.mean(diffs_4)),
            "fourfold_diff_std": float(np.std(diffs_4)),
            "fourfold_n_positive_diff": int(sum(1 for d in diffs_4 if d > 0)),
            "fourfold_lift_mean": float(np.mean(lifts_4)) if lifts_4 else 0,
            "eightfold_diff_mean": float(np.mean(diffs_8)),
            "eightfold_n_positive_diff": int(sum(1 for d in diffs_8 if d > 0)),
            "eightfold_lift_mean": float(np.mean(lifts_8)) if lifts_8 else 0,
            "eightfold_n_lift_positive": int(sum(1 for l in lifts_8 if l > 1.0)),
        },
    }
    out_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44c_subwindow.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
