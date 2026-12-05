"""Stage44g — K=50 OOS-robust signal validation.

走完整一遍：
  1. Walk-forward (rolling, train=120/test=60) at K=50：每 fold 输出 (cold, hot, train_diff, test_diff)
  2. Paired bootstrap on full 240 periods using K=50 + 最常被选中的 (cold, hot) 阈值
  3. Sub-window 4-fold & 8-fold at K=50 with fixed best thresholds
  4. K=50 vs K=30 直接对比 walk-forward fold diff（带 paired t）

输出 stage44g_k50_validate.json + .log
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TICKET_COST = 2.0
OUT_DIR = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520"


def trailing_hit4plus_rate(per_period: list[dict], idx: int, k: int) -> float | None:
    start = max(0, idx - k)
    win = per_period[start:idx]
    if len(win) < k:
        return None
    n_hit = sum(1 for p in win if p["period_hit4plus"])
    return n_hit / len(win)


def apply_strategy_on_indices(
    pp_all: list[dict],
    indices: list[int],
    k: int,
    cold: float,
    hot: float,
) -> dict:
    base_net = base_cost = 0.0
    rev_net = rev_cost = 0.0
    n_bet = n_abstain = 0
    n_hit5 = n_hit4 = 0
    for i in indices:
        p = pp_all[i]
        rate = trailing_hit4plus_rate(pp_all, i, k)
        net = float(p["period_net"])
        cost = float(p["n_tickets"]) * TICKET_COST
        base_net += net
        base_cost += cost
        if rate is None or rate < hot:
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
        "n_hit5_in_bet": n_hit5,
        "n_hit4plus_in_bet": n_hit4,
    }


def find_best_thresh_on_train(
    pp_all: list[dict], train_idx: list[int], k: int, min_bet: int = 30,
) -> dict | None:
    best = None
    for tc in [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20]:
        for th in [0.20, 0.22, 0.25, 0.28, 0.30, 0.32]:
            if th <= tc:
                continue
            r = apply_strategy_on_indices(pp_all, train_idx, k, tc, th)
            if r["n_bet"] < min_bet:
                continue
            if best is None or r["diff"] > best["diff"]:
                best = {"cold": tc, "hot": th, **r}
    return best


def walk_forward_rolling(
    pp: list[dict], k: int, train_size: int, test_size: int,
) -> list[dict]:
    folds = []
    n = len(pp)
    t = train_size
    while t + test_size <= n:
        train_idx = list(range(t))
        test_idx = list(range(t, t + test_size))
        best = find_best_thresh_on_train(pp, train_idx, k)
        if best is None:
            t += test_size
            continue
        oos = apply_strategy_on_indices(pp, test_idx, k, best["cold"], best["hot"])
        folds.append({
            "train_end_idx": t,
            "test_start_period": pp[test_idx[0]]["period"],
            "test_end_period": pp[test_idx[-1]]["period"],
            "best_cold": best["cold"],
            "best_hot": best["hot"],
            "train_diff": best["diff"],
            "train_n_bet": best["n_bet"],
            "test_base_roi": oos["base_roi"],
            "test_rev_roi": oos["rev_roi"],
            "test_diff": oos["diff"],
            "test_n_bet": oos["n_bet"],
            "test_n_abstain": oos["n_abstain"],
            "test_n_hit5": oos["n_hit5_in_bet"],
            "test_n_hit4plus": oos["n_hit4plus_in_bet"],
        })
        t += test_size
    return folds


def paired_bootstrap_fixed_thresh(
    pp: list[dict], k: int, cold: float, hot: float,
    n_boot: int = 5000, block_size: int = 5, seed: int = 42,
) -> dict:
    """Block bootstrap: resample contiguous blocks, recompute trailing from sample, diff per sample."""
    rng = np.random.default_rng(seed)
    n = len(pp)
    n_blocks = max(1, n // block_size)
    diffs = []
    base_rois = []
    rev_rois = []
    for _ in range(n_boot):
        starts = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        sample = []
        for s in starts:
            sample.extend(pp[int(s):int(s) + block_size])
        # recompute trailing on sample
        base_net = base_cost = 0.0
        rev_net = rev_cost = 0.0
        for i, p in enumerate(sample):
            net = float(p["period_net"])
            cost = float(p["n_tickets"]) * TICKET_COST
            base_net += net
            base_cost += cost
            rate = trailing_hit4plus_rate(sample, i, k)
            if rate is None or rate < hot:
                rev_net += net
                rev_cost += cost
        if base_cost == 0 or rev_cost == 0:
            continue
        b = (base_net + base_cost) / base_cost - 1
        r = (rev_net + rev_cost) / rev_cost - 1
        base_rois.append(b)
        rev_rois.append(r)
        diffs.append(r - b)
    diffs = np.array(diffs)
    return {
        "n_boot_valid": len(diffs),
        "mean_diff": float(diffs.mean()),
        "diff_p05": float(np.percentile(diffs, 5)),
        "diff_p50": float(np.percentile(diffs, 50)),
        "diff_p95": float(np.percentile(diffs, 95)),
        "p_value_one_sided": float((diffs <= 0).mean()),
        "mean_base_roi": float(np.mean(base_rois)),
        "mean_rev_roi": float(np.mean(rev_rois)),
    }


def subwindow_analysis(
    pp: list[dict], k: int, cold: float, hot: float, n_folds: int,
) -> list[dict]:
    n = len(pp)
    sub = n // n_folds
    out = []
    for i in range(n_folds):
        start = i * sub
        end = (i + 1) * sub if i < n_folds - 1 else n
        idx = list(range(start, end))
        r = apply_strategy_on_indices(pp, idx, k, cold, hot)
        out.append({
            "window": f"w{i+1}",
            "start_period": pp[start]["period"],
            "end_period": pp[end - 1]["period"],
            "n_periods": end - start,
            "base_roi": r["base_roi"],
            "rev_roi": r["rev_roi"],
            "diff": r["diff"],
            "n_bet": r["n_bet"],
            "n_abstain": r["n_abstain"],
            "abstain_rate": r["n_abstain"] / (end - start),
        })
    return out


def main():
    pp_path = OUT_DIR / "stage44_per_period.json"
    pp = json.loads(pp_path.read_text(encoding="utf-8"))
    print(f"loaded {len(pp)} periods")

    # === Step 1: K=50 walk-forward fold details ===
    print("\n=== Step 1: K=50 walk-forward (train=120, test=60) ===")
    print(f"{'fold':<6} {'test_range':<22} {'cold':<6} {'hot':<6} "
          f"{'tr_diff':<10} {'te_base':<10} {'te_rev':<10} {'te_diff':<10} "
          f"{'te_bet':<7} {'te_abs':<7} {'te_h5':<5} {'te_h4+':<7}")
    print("-" * 120)
    k50_folds = walk_forward_rolling(pp, k=50, train_size=120, test_size=60)
    for i, r in enumerate(k50_folds):
        print(
            f"{i+1:<6} [{r['test_start_period']}-{r['test_end_period']}] "
            f"{r['best_cold']:<6.2f} {r['best_hot']:<6.2f} "
            f"{r['train_diff']:<+10.4f} {r['test_base_roi']:<+10.4f} {r['test_rev_roi']:<+10.4f} "
            f"{r['test_diff']:<+10.4f} {r['test_n_bet']:<7} {r['test_n_abstain']:<7} "
            f"{r['test_n_hit5']:<5} {r['test_n_hit4plus']:<7}"
        )
    diffs = [r["test_diff"] for r in k50_folds]
    print(f"  Mean diff: {np.mean(diffs):+.4f}, Median: {np.median(diffs):+.4f}, "
          f"n_pos: {sum(1 for d in diffs if d > 0)}/{len(diffs)}")

    # 找出最常被选中的 (cold, hot)
    thresh_counter = Counter((r["best_cold"], r["best_hot"]) for r in k50_folds)
    most_common_thresh, count = thresh_counter.most_common(1)[0]
    cold_locked, hot_locked = most_common_thresh
    print(f"\nMost common (cold, hot) in walk-forward: ({cold_locked}, {hot_locked}), seen in {count}/{len(k50_folds)} folds")

    # === Step 2: K=50 walk-forward with finer test_size for more folds ===
    print(f"\n=== Step 2: K=50 walk-forward (train=80, test=30) — more folds ===")
    print(f"{'fold':<6} {'test_range':<22} {'cold':<6} {'hot':<6} {'tr_diff':<10} "
          f"{'te_base':<10} {'te_rev':<10} {'te_diff':<10} {'te_bet':<7} {'te_abs':<7}")
    print("-" * 110)
    k50_fine = walk_forward_rolling(pp, k=50, train_size=80, test_size=30)
    for i, r in enumerate(k50_fine):
        print(
            f"{i+1:<6} [{r['test_start_period']}-{r['test_end_period']}] "
            f"{r['best_cold']:<6.2f} {r['best_hot']:<6.2f} "
            f"{r['train_diff']:<+10.4f} {r['test_base_roi']:<+10.4f} {r['test_rev_roi']:<+10.4f} "
            f"{r['test_diff']:<+10.4f} {r['test_n_bet']:<7} {r['test_n_abstain']:<7}"
        )
    fine_diffs = [r["test_diff"] for r in k50_fine]
    print(f"  Mean diff: {np.mean(fine_diffs):+.4f}, Median: {np.median(fine_diffs):+.4f}, "
          f"n_pos: {sum(1 for d in fine_diffs if d > 0)}/{len(fine_diffs)}")

    # === Step 3: paired bootstrap full 240 with K=50, locked thresh ===
    print(f"\n=== Step 3: Paired bootstrap (full 240) K=50 cold≤{cold_locked} hot≥{hot_locked} ===")
    pb = paired_bootstrap_fixed_thresh(pp, k=50, cold=cold_locked, hot=hot_locked, n_boot=5000)
    print(f"  n_boot_valid: {pb['n_boot_valid']}")
    print(f"  mean base_roi: {pb['mean_base_roi']:+.4f}")
    print(f"  mean rev_roi:  {pb['mean_rev_roi']:+.4f}")
    print(f"  mean diff:     {pb['mean_diff']:+.4f}")
    print(f"  diff 90% CI:   [{pb['diff_p05']:+.4f}, {pb['diff_p95']:+.4f}]")
    print(f"  median diff:   {pb['diff_p50']:+.4f}")
    print(f"  p-value (one-sided, H1: rev > base): {pb['p_value_one_sided']:.4f}")

    # === Step 4: sub-window 4-fold & 8-fold at K=50 ===
    print(f"\n=== Step 4: Sub-window stability K=50 (locked cold≤{cold_locked}, hot≥{hot_locked}) ===")
    print(f"-- 4-fold --")
    print(f"{'window':<6} {'period_range':<22} {'n':<5} {'base':<10} {'rev':<10} {'diff':<10} {'bet':<6} {'abst':<6}")
    sw4 = subwindow_analysis(pp, 50, cold_locked, hot_locked, 4)
    for w in sw4:
        print(f"{w['window']:<6} [{w['start_period']}-{w['end_period']}] {w['n_periods']:<5} "
              f"{w['base_roi']:<+10.4f} {w['rev_roi']:<+10.4f} {w['diff']:<+10.4f} "
              f"{w['n_bet']:<6} {w['n_abstain']:<6}")
    diff4 = [w["diff"] for w in sw4]
    print(f"  4-fold mean diff: {np.mean(diff4):+.4f}, n_pos: {sum(1 for d in diff4 if d > 0)}/4")

    print(f"\n-- 8-fold --")
    print(f"{'window':<6} {'period_range':<22} {'n':<5} {'base':<10} {'rev':<10} {'diff':<10} {'bet':<6} {'abst':<6}")
    sw8 = subwindow_analysis(pp, 50, cold_locked, hot_locked, 8)
    for w in sw8:
        print(f"{w['window']:<6} [{w['start_period']}-{w['end_period']}] {w['n_periods']:<5} "
              f"{w['base_roi']:<+10.4f} {w['rev_roi']:<+10.4f} {w['diff']:<+10.4f} "
              f"{w['n_bet']:<6} {w['n_abstain']:<6}")
    diff8 = [w["diff"] for w in sw8]
    print(f"  8-fold mean diff: {np.mean(diff8):+.4f}, n_pos: {sum(1 for d in diff8 if d > 0)}/8")

    # === Step 5: K=50 vs K=30 head-to-head walk-forward ===
    print(f"\n=== Step 5: K=50 vs K=30 paired walk-forward (train=120, test=60) ===")
    k30_folds = walk_forward_rolling(pp, k=30, train_size=120, test_size=60)
    print(f"{'fold':<6} {'K30_diff':<12} {'K50_diff':<12} {'K50-K30':<12}")
    pair_diffs = []
    for i, (r30, r50) in enumerate(zip(k30_folds, k50_folds)):
        d = r50["test_diff"] - r30["test_diff"]
        pair_diffs.append(d)
        print(f"{i+1:<6} {r30['test_diff']:<+12.4f} {r50['test_diff']:<+12.4f} {d:<+12.4f}")
    print(f"  Mean K50-K30: {np.mean(pair_diffs):+.4f}")

    # Verdict
    n_pos_k50 = sum(1 for d in diffs if d > 0)
    if pb["p_value_one_sided"] < 0.10 and n_pos_k50 / max(1, len(diffs)) >= 0.6:
        verdict = "K50_robust_OOS_signal"
    elif pb["p_value_one_sided"] < 0.20 and n_pos_k50 / max(1, len(diffs)) >= 0.5:
        verdict = "K50_marginal_OOS_signal"
    else:
        verdict = "K50_inconclusive"
    print(f"\nVerdict: {verdict}")

    out = {
        "config": {"K": 50, "train_size": 120, "test_size": 60,
                   "thresh_locked_cold": cold_locked, "thresh_locked_hot": hot_locked},
        "walk_forward_train120_test60": k50_folds,
        "walk_forward_train80_test30": k50_fine,
        "paired_bootstrap_full240": pb,
        "subwindow_4fold": sw4,
        "subwindow_8fold": sw8,
        "k50_vs_k30_pair": [{"fold": i+1, "k30_diff": r30["test_diff"],
                              "k50_diff": r50["test_diff"],
                              "delta": r50["test_diff"] - r30["test_diff"]}
                             for i, (r30, r50) in enumerate(zip(k30_folds, k50_folds))],
        "summary": {
            "walk_forward_mean_diff": float(np.mean(diffs)) if diffs else None,
            "walk_forward_n_positive": int(sum(1 for d in diffs if d > 0)),
            "walk_forward_fine_mean_diff": float(np.mean(fine_diffs)) if fine_diffs else None,
            "walk_forward_fine_n_positive": int(sum(1 for d in fine_diffs if d > 0)),
            "paired_bootstrap_p_value": pb["p_value_one_sided"],
            "subwindow_4fold_n_positive": int(sum(1 for d in diff4 if d > 0)),
            "subwindow_8fold_n_positive": int(sum(1 for d in diff8 if d > 0)),
            "verdict": verdict,
        },
    }
    out_path = OUT_DIR / "stage44g_k50_validate.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
