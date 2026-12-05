"""Stage44i — Single-step rolling walk-forward (最严格的 OOS 检验).

思路：
  - train window size = 120 (固定大小, 滚动)
  - 每步 t in [120, 239]：用 pp[t-120:t] sweep 找最佳 (cold, hot)，对 t 这一期做 OOS 决策
  - 得到 120 个 OOS decisions 序列
  - 在 OOS 序列上：
    1) 直接计算 baseline_ROI vs reversion_ROI (实际"上线"会得到的)
    2) Paired bootstrap on (period_outcome_bet - period_outcome_baseline) — 但 baseline always bet，所以 paired bootstrap on abstain set vs bet set 的差异
    3) Bet vs abstain hit4+/hit5 rate 对比
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TICKET_COST = 2.0
OUT_DIR = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520"


def trailing_rate(pp: list[dict], idx: int, k: int, level: int) -> float | None:
    start = max(0, idx - k)
    win = pp[start:idx]
    if len(win) < k:
        return None
    return sum(1 for p in win if p["max_hit"] >= level) / len(win)


def evaluate_thresh_on_window(
    pp: list[dict], indices: list[int], k: int, level: int, cold: float, hot: float,
) -> dict:
    base_net = base_cost = 0.0
    rev_net = rev_cost = 0.0
    n_bet = 0
    for i in indices:
        p = pp[i]
        rate = trailing_rate(pp, i, k, level)
        net = float(p["period_net"])
        cost = float(p["n_tickets"]) * TICKET_COST
        base_net += net
        base_cost += cost
        if rate is None or rate < hot:
            rev_net += net
            rev_cost += cost
            n_bet += 1
    base_roi = (base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0
    rev_roi = (rev_net + rev_cost) / rev_cost - 1 if rev_cost > 0 else 0
    return {
        "base_roi": base_roi,
        "rev_roi": rev_roi,
        "diff": rev_roi - base_roi,
        "n_bet": n_bet,
    }


def find_best_thresh(
    pp: list[dict], indices: list[int], k: int, level: int,
    cold_grid: list[float], hot_grid: list[float], min_bet: int = 30,
) -> dict | None:
    best = None
    for tc in cold_grid:
        for th in hot_grid:
            if th <= tc:
                continue
            r = evaluate_thresh_on_window(pp, indices, k, level, tc, th)
            if r["n_bet"] < min_bet:
                continue
            if best is None or r["diff"] > best["diff"]:
                best = {"cold": tc, "hot": th, **r}
    return best


def single_step_walk_forward(
    pp: list[dict], k: int, level: int,
    cold_grid: list[float], hot_grid: list[float],
    train_size: int = 120,
) -> list[dict]:
    """Each step t: train on pp[t-train_size:t], OOS decide for pp[t]."""
    decisions = []
    n = len(pp)
    for t in range(train_size, n):
        train_idx = list(range(t - train_size, t))
        best = find_best_thresh(pp, train_idx, k, level, cold_grid, hot_grid)
        if best is None:
            continue
        rate_t = trailing_rate(pp, t, k, level)
        bet = rate_t is None or rate_t < best["hot"]
        p = pp[t]
        decisions.append({
            "idx": t,
            "period": p["period"],
            "trailing_rate": rate_t,
            "best_cold": best["cold"],
            "best_hot": best["hot"],
            "train_diff": best["diff"],
            "bet": bet,
            "period_net": float(p["period_net"]),
            "period_cost": float(p["n_tickets"]) * TICKET_COST,
            "period_hit5": bool(p["period_hit5"]),
            "period_hit4plus": bool(p["period_hit4plus"]),
        })
    return decisions


def summarize_decisions(decisions: list[dict]) -> dict:
    if not decisions:
        return {"verdict": "no_decisions"}
    base_net = sum(d["period_net"] for d in decisions)
    base_cost = sum(d["period_cost"] for d in decisions)
    bet_dec = [d for d in decisions if d["bet"]]
    abs_dec = [d for d in decisions if not d["bet"]]
    rev_net = sum(d["period_net"] for d in bet_dec)
    rev_cost = sum(d["period_cost"] for d in bet_dec)
    base_roi = (base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0
    rev_roi = (rev_net + rev_cost) / rev_cost - 1 if rev_cost > 0 else 0
    # hit4+ rates
    base_h4 = sum(1 for d in decisions if d["period_hit4plus"]) / len(decisions)
    base_h5 = sum(1 for d in decisions if d["period_hit5"]) / len(decisions)
    bet_h4 = sum(1 for d in bet_dec if d["period_hit4plus"]) / len(bet_dec) if bet_dec else 0
    bet_h5 = sum(1 for d in bet_dec if d["period_hit5"]) / len(bet_dec) if bet_dec else 0
    abs_h4 = sum(1 for d in abs_dec if d["period_hit4plus"]) / len(abs_dec) if abs_dec else 0
    abs_h5 = sum(1 for d in abs_dec if d["period_hit5"]) / len(abs_dec) if abs_dec else 0
    return {
        "n_decisions": len(decisions),
        "n_bet": len(bet_dec),
        "n_abstain": len(abs_dec),
        "base_roi": base_roi,
        "rev_roi": rev_roi,
        "diff": rev_roi - base_roi,
        "base_hit4plus_rate": base_h4,
        "base_hit5_rate": base_h5,
        "bet_hit4plus_rate": bet_h4,
        "bet_hit5_rate": bet_h5,
        "abstain_hit4plus_rate": abs_h4,
        "abstain_hit5_rate": abs_h5,
        "lift_hit4plus": bet_h4 / base_h4 if base_h4 > 0 else 0,
        "abstain_negative_hit4plus": 1 - abs_h4 / base_h4 if base_h4 > 0 else 0,
    }


def permutation_test(
    decisions: list[dict], n_perm: int = 5000, seed: int = 42,
) -> dict:
    """H0: bet/abstain labels are random.
    Test stat: rev_roi - base_roi (observed).
    Permute the bet labels and recompute."""
    rng = np.random.default_rng(seed)
    nets = np.array([d["period_net"] for d in decisions])
    costs = np.array([d["period_cost"] for d in decisions])
    bet_mask = np.array([d["bet"] for d in decisions])
    n_bet = bet_mask.sum()
    base_roi = (nets.sum() + costs.sum()) / costs.sum() - 1
    rev_roi = (nets[bet_mask].sum() + costs[bet_mask].sum()) / costs[bet_mask].sum() - 1 if n_bet else 0
    observed = rev_roi - base_roi
    if n_bet == 0 or n_bet == len(decisions):
        return {"observed_diff": observed, "p_value_one_sided": 1.0, "p_value_two_sided": 1.0}
    perm_diffs = []
    n = len(decisions)
    for _ in range(n_perm):
        perm_idx = rng.choice(n, n_bet, replace=False)
        m = np.zeros(n, dtype=bool)
        m[perm_idx] = True
        p_rev = (nets[m].sum() + costs[m].sum()) / costs[m].sum() - 1
        perm_diffs.append(p_rev - base_roi)
    perm_diffs = np.array(perm_diffs)
    return {
        "observed_diff": float(observed),
        "p_value_one_sided": float((perm_diffs >= observed).mean()),
        "p_value_two_sided": float((np.abs(perm_diffs) >= abs(observed)).mean()),
        "perm_p05": float(np.percentile(perm_diffs, 5)),
        "perm_p50": float(np.percentile(perm_diffs, 50)),
        "perm_p95": float(np.percentile(perm_diffs, 95)),
        "n_bet": int(n_bet),
        "n_perm": n_perm,
    }


def main():
    pp_path = OUT_DIR / "stage44_per_period.json"
    pp = json.loads(pp_path.read_text(encoding="utf-8"))
    print(f"loaded {len(pp)} periods")

    configs = [
        ("K=30 hit4+", 30, 4, [0.05, 0.08, 0.10, 0.12, 0.15], [0.20, 0.22, 0.25, 0.28, 0.30]),
        ("K=50 hit4+", 50, 4, [0.05, 0.08, 0.10, 0.12, 0.15], [0.20, 0.22, 0.25, 0.28, 0.30]),
        ("K=30 hit3+", 30, 3, [0.40, 0.45, 0.50], [0.55, 0.60, 0.65, 0.70]),
        ("K=50 hit3+", 50, 3, [0.40, 0.45, 0.50], [0.55, 0.60, 0.65, 0.70]),
        ("K=20 hit4+", 20, 4, [0.05, 0.08, 0.10, 0.12, 0.15], [0.20, 0.25, 0.30, 0.35]),
    ]

    results = []
    for name, k, level, cold_grid, hot_grid in configs:
        print(f"\n========== {name} ==========")
        decisions = single_step_walk_forward(pp, k, level, cold_grid, hot_grid)
        if not decisions:
            print("  no decisions")
            continue
        # Threshold drift summary
        cold_counter = Counter(d["best_cold"] for d in decisions)
        hot_counter = Counter(d["best_hot"] for d in decisions)
        print(f"  n_decisions: {len(decisions)}, cold dist: {dict(cold_counter)}, hot dist: {dict(hot_counter)}")
        summ = summarize_decisions(decisions)
        print(f"  n_bet={summ['n_bet']}, n_abstain={summ['n_abstain']}")
        print(f"  base_ROI={summ['base_roi']:+.4f}, rev_ROI={summ['rev_roi']:+.4f}, diff={summ['diff']:+.4f}")
        print(f"  base_hit4+={summ['base_hit4plus_rate']:.4f}, bet_hit4+={summ['bet_hit4plus_rate']:.4f}, "
              f"abstain_hit4+={summ['abstain_hit4plus_rate']:.4f}, lift={summ['lift_hit4plus']:.3f}")
        print(f"  base_hit5={summ['base_hit5_rate']:.4f}, bet_hit5={summ['bet_hit5_rate']:.4f}, "
              f"abstain_hit5={summ['abstain_hit5_rate']:.4f}")
        perm = permutation_test(decisions)
        print(f"  permutation test: observed_diff={perm['observed_diff']:+.4f}, "
              f"p_one_sided={perm['p_value_one_sided']:.4f}, p_two_sided={perm['p_value_two_sided']:.4f}")
        results.append({
            "config": name,
            "k": k, "level": level,
            "decisions_summary": summ,
            "permutation_test": perm,
            "cold_dist": {str(k): v for k, v in cold_counter.items()},
            "hot_dist": {str(k): v for k, v in hot_counter.items()},
        })

    print("\n========== SUMMARY ==========")
    print(f"{'config':<18} {'n_bet':<7} {'n_abs':<7} {'base_ROI':<10} {'rev_ROI':<10} "
          f"{'diff':<10} {'lift_h4+':<10} {'perm_p':<10}")
    print("-" * 100)
    for r in results:
        s = r["decisions_summary"]
        p = r["permutation_test"]
        print(f"{r['config']:<18} {s['n_bet']:<7} {s['n_abstain']:<7} "
              f"{s['base_roi']:<+10.4f} {s['rev_roi']:<+10.4f} {s['diff']:<+10.4f} "
              f"{s['lift_hit4plus']:<10.3f} {p['p_value_one_sided']:<10.4f}")

    out_path = OUT_DIR / "stage44i_single_step_oos.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
