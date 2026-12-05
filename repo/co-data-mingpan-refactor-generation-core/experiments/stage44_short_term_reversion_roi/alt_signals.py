"""Stage44h — 替代信号定义探索。

K=30 hit4+ trailing 已在 OOS 否决。尝试：
  Signal A: trailing K hit3+ rate (max_hit >= 3, 全样本 52% → noise 更小)
  Signal B: trailing K hit4+ rate (已知 baseline)
  Signal C: EWMA hit4+ with alpha=0.10
  Signal D: trailing K hit5 rate (rare event, K=60 起)
  Signal E: z-score of trailing hit4+ relative to long-window mean/std (regime-anchored)

每个信号：
  - K sweep walk-forward (train=120, test=60)
  - paired bootstrap (full 240) with best (K, cold, hot) from in-sample sweep
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TICKET_COST = 2.0
OUT_DIR = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520"


def hit_at(p: dict, level: int) -> bool:
    return p["max_hit"] >= level


def trailing_rate(pp: list[dict], idx: int, k: int, level: int) -> float | None:
    """Trailing K-period rate of max_hit >= level."""
    start = max(0, idx - k)
    win = pp[start:idx]
    if len(win) < k:
        return None
    return sum(1 for p in win if hit_at(p, level)) / len(win)


def ewma_rate(pp: list[dict], idx: int, alpha: float, level: int, min_warmup: int = 20) -> float | None:
    if idx < min_warmup:
        return None
    v = sum(1 for p in pp[:min_warmup] if hit_at(p, level)) / min_warmup
    for j in range(min_warmup, idx):
        x = 1.0 if hit_at(pp[j], level) else 0.0
        v = alpha * x + (1 - alpha) * v
    return v


def z_score_trailing(pp: list[dict], idx: int, k_short: int, k_long: int, level: int) -> float | None:
    if idx < k_long:
        return None
    short = trailing_rate(pp, idx, k_short, level)
    if short is None:
        return None
    long_win = pp[max(0, idx - k_long):idx]
    arr = np.array([1.0 if hit_at(p, level) else 0.0 for p in long_win])
    mu = arr.mean()
    sd = arr.std()
    if sd < 1e-9:
        return None
    return (short - mu) / sd


def apply_strategy_generic(
    pp_all: list[dict],
    indices: list[int],
    signal_fn,  # takes (pp, idx) -> float | None
    cold: float,
    hot: float,
) -> dict:
    base_net = base_cost = 0.0
    rev_net = rev_cost = 0.0
    n_bet = n_abstain = 0
    n_hit5 = n_hit4 = 0
    for i in indices:
        p = pp_all[i]
        s = signal_fn(pp_all, i)
        net = float(p["period_net"])
        cost = float(p["n_tickets"]) * TICKET_COST
        base_net += net
        base_cost += cost
        if s is None or s < hot:
            rev_net += net
            rev_cost += cost
            n_bet += 1
            if p["period_hit5"]: n_hit5 += 1
            if p["period_hit4plus"]: n_hit4 += 1
        else:
            n_abstain += 1
    base_roi = (base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0
    rev_roi = (rev_net + rev_cost) / rev_cost - 1 if rev_cost > 0 else 0
    return {
        "base_roi": base_roi,
        "rev_roi": rev_roi,
        "diff": rev_roi - base_roi,
        "n_bet": n_bet,
        "n_abstain": n_abstain,
        "n_hit5": n_hit5,
        "n_hit4plus": n_hit4,
    }


def find_best_thresh(
    pp_all: list[dict], train_idx: list[int], signal_fn,
    cold_grid: list[float], hot_grid: list[float], min_bet: int = 30,
) -> dict | None:
    best = None
    for tc in cold_grid:
        for th in hot_grid:
            if th <= tc:
                continue
            r = apply_strategy_generic(pp_all, train_idx, signal_fn, tc, th)
            if r["n_bet"] < min_bet:
                continue
            if best is None or r["diff"] > best["diff"]:
                best = {"cold": tc, "hot": th, **r}
    return best


def walk_forward_signal(
    pp: list[dict], signal_fn,
    cold_grid: list[float], hot_grid: list[float],
    train_size: int = 120, test_size: int = 60,
) -> list[dict]:
    folds = []
    n = len(pp)
    t = train_size
    while t + test_size <= n:
        tr = list(range(t))
        te = list(range(t, t + test_size))
        best = find_best_thresh(pp, tr, signal_fn, cold_grid, hot_grid)
        if best is None:
            t += test_size
            continue
        oos = apply_strategy_generic(pp, te, signal_fn, best["cold"], best["hot"])
        folds.append({
            "test_start_period": pp[te[0]]["period"],
            "test_end_period": pp[te[-1]]["period"],
            "best_cold": best["cold"],
            "best_hot": best["hot"],
            "train_diff": best["diff"],
            "test_base_roi": oos["base_roi"],
            "test_rev_roi": oos["rev_roi"],
            "test_diff": oos["diff"],
            "test_n_bet": oos["n_bet"],
            "test_n_abstain": oos["n_abstain"],
        })
        t += test_size
    return folds


def paired_bootstrap_signal(
    pp: list[dict], signal_fn, cold: float, hot: float,
    n_boot: int = 5000, block_size: int = 5, seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(pp)
    n_blocks = max(1, n // block_size)
    diffs = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        sample = []
        for s in starts:
            sample.extend(pp[int(s):int(s) + block_size])
        base_net = base_cost = 0.0
        rev_net = rev_cost = 0.0
        for i, p in enumerate(sample):
            net = float(p["period_net"])
            cost = float(p["n_tickets"]) * TICKET_COST
            base_net += net
            base_cost += cost
            sval = signal_fn(sample, i)
            if sval is None or sval < hot:
                rev_net += net
                rev_cost += cost
        if base_cost == 0 or rev_cost == 0:
            continue
        diffs.append((rev_net + rev_cost) / rev_cost - (base_net + base_cost) / base_cost)
    diffs = np.array(diffs)
    return {
        "n_boot_valid": len(diffs),
        "mean_diff": float(diffs.mean()),
        "p05": float(np.percentile(diffs, 5)),
        "p50": float(np.percentile(diffs, 50)),
        "p95": float(np.percentile(diffs, 95)),
        "p_value_one_sided": float((diffs <= 0).mean()),
    }


def eval_one_signal(
    pp: list[dict], name: str, signal_fn,
    cold_grid: list[float], hot_grid: list[float],
) -> dict:
    print(f"\n========== Signal: {name} ==========")
    folds = walk_forward_signal(pp, signal_fn, cold_grid, hot_grid)
    if not folds:
        print("  no folds")
        return {"signal": name, "walk_forward_folds": [], "verdict": "no_folds"}
    print(f"{'fold':<5} {'test_range':<22} {'cold':<7} {'hot':<7} "
          f"{'tr_diff':<10} {'te_base':<10} {'te_rev':<10} {'te_diff':<10} {'te_bet':<6} {'te_abs':<6}")
    print("-" * 110)
    for i, r in enumerate(folds):
        print(f"{i+1:<5} [{r['test_start_period']}-{r['test_end_period']}] "
              f"{r['best_cold']:<7} {r['best_hot']:<7} "
              f"{r['train_diff']:<+10.4f} {r['test_base_roi']:<+10.4f} {r['test_rev_roi']:<+10.4f} "
              f"{r['test_diff']:<+10.4f} {r['test_n_bet']:<6} {r['test_n_abstain']:<6}")
    diffs = [r["test_diff"] for r in folds]
    n_pos = sum(1 for d in diffs if d > 0)
    print(f"  walk_forward: mean_diff={np.mean(diffs):+.4f}, n_pos={n_pos}/{len(diffs)}")

    # Use most common (cold, hot) for paired bootstrap
    from collections import Counter
    common, count = Counter((r["best_cold"], r["best_hot"]) for r in folds).most_common(1)[0]
    print(f"  most common thresh (cold, hot): {common}, seen {count}/{len(folds)}")
    pb = paired_bootstrap_signal(pp, signal_fn, common[0], common[1])
    print(f"  paired bootstrap: mean_diff={pb['mean_diff']:+.4f}, "
          f"90% CI=[{pb['p05']:+.4f}, {pb['p95']:+.4f}], p={pb['p_value_one_sided']:.4f}")

    if pb["p_value_one_sided"] < 0.05 and n_pos / len(folds) >= 0.6:
        verdict = "robust_OOS_signal"
    elif pb["p_value_one_sided"] < 0.10 and n_pos / len(folds) >= 0.5:
        verdict = "marginal_OOS_signal"
    else:
        verdict = "OOS_inconclusive"
    print(f"  verdict: {verdict}")

    return {
        "signal": name,
        "walk_forward_folds": folds,
        "walk_forward_mean_diff": float(np.mean(diffs)),
        "walk_forward_n_positive": n_pos,
        "walk_forward_n_folds": len(folds),
        "locked_cold": common[0],
        "locked_hot": common[1],
        "paired_bootstrap": pb,
        "verdict": verdict,
    }


def main():
    pp_path = OUT_DIR / "stage44_per_period.json"
    pp = json.loads(pp_path.read_text(encoding="utf-8"))
    print(f"loaded {len(pp)} periods")

    # Define signal functions and threshold grids
    signals = []

    # A: trailing K=30 hit3+ rate (level 0.45-0.65 typical, sweep wider)
    for k in [20, 30, 50]:
        signals.append((
            f"hit3+_trailing_K{k}",
            lambda pp_, idx, k=k: trailing_rate(pp_, idx, k, level=3),
            [0.40, 0.45, 0.48, 0.50],
            [0.55, 0.60, 0.65, 0.70],
        ))

    # B: trailing K=30 hit4+ rate (re-check as baseline)
    for k in [30, 50]:
        signals.append((
            f"hit4+_trailing_K{k}",
            lambda pp_, idx, k=k: trailing_rate(pp_, idx, k, level=4),
            [0.05, 0.08, 0.10, 0.12, 0.15],
            [0.20, 0.22, 0.25, 0.28, 0.30],
        ))

    # C: EWMA hit4+ with alpha
    for alpha in [0.05, 0.10, 0.20]:
        signals.append((
            f"hit4+_ewma_a{alpha}",
            lambda pp_, idx, a=alpha: ewma_rate(pp_, idx, a, level=4),
            [0.10, 0.13, 0.15, 0.17],
            [0.20, 0.22, 0.25, 0.28],
        ))

    # D: hit3+ EWMA
    for alpha in [0.05, 0.10]:
        signals.append((
            f"hit3+_ewma_a{alpha}",
            lambda pp_, idx, a=alpha: ewma_rate(pp_, idx, a, level=3),
            [0.40, 0.45, 0.50],
            [0.55, 0.60, 0.65, 0.70],
        ))

    # E: z-score: K=30 vs K=120 (only valid if idx >= 120)
    signals.append((
        "hit4+_z_K30_vs_K120",
        lambda pp_, idx: z_score_trailing(pp_, idx, 30, 120, level=4),
        [-1.0, -0.5, 0.0, 0.5],
        [1.0, 1.5, 2.0],
    ))
    signals.append((
        "hit3+_z_K30_vs_K120",
        lambda pp_, idx: z_score_trailing(pp_, idx, 30, 120, level=3),
        [-1.0, -0.5, 0.0, 0.5],
        [1.0, 1.5, 2.0],
    ))

    results = []
    for (name, fn, cold_grid, hot_grid) in signals:
        r = eval_one_signal(pp, name, fn, cold_grid, hot_grid)
        results.append(r)

    # Summary table
    print("\n\n========== SUMMARY ==========")
    print(f"{'signal':<28} {'wf_mean':<10} {'wf_n_pos':<10} "
          f"{'pb_mean':<10} {'pb_p':<10} {'verdict':<24}")
    print("-" * 100)
    for r in results:
        if r["verdict"] == "no_folds":
            print(f"{r['signal']:<28} no_folds")
            continue
        print(f"{r['signal']:<28} {r['walk_forward_mean_diff']:<+10.4f} "
              f"{r['walk_forward_n_positive']}/{r['walk_forward_n_folds']:<8} "
              f"{r['paired_bootstrap']['mean_diff']:<+10.4f} "
              f"{r['paired_bootstrap']['p_value_one_sided']:<10.4f} "
              f"{r['verdict']:<24}")

    out_path = OUT_DIR / "stage44h_alt_signals.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
