"""Stage44j — Deep-dive on K=50 hit4+ marginal signal.

Stage44i 发现：K=50 hit4+ single-step rolling OOS：
  - n_bet=29/120, rev_ROI=+5.09 vs base_ROI=+1.94, diff=+3.15
  - hit4+ lift=1.226, hit5 lift=2.07
  - permutation p_one_sided=0.093 (marginal)

进一步：
  1. Hot grid 细化 (0.15, 0.17, 0.18, 0.20, 0.22, 0.25)
  2. 双重过滤：K=50 hit4+ cold AND K=50 hit3+ cold 才下注
  3. K 网格 (40, 45, 50, 55, 60) sweep
  4. 分时段验证：把 120 个 OOS decisions 切成早/中/晚三段，看信号是否稳定
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TICKET_COST = 2.0
OUT_DIR = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520"


def trailing_rate(pp, idx, k, level):
    start = max(0, idx - k)
    win = pp[start:idx]
    if len(win) < k:
        return None
    return sum(1 for p in win if p["max_hit"] >= level) / len(win)


def evaluate_fixed_thresh(pp, indices, k, level, hot):
    """Bet if trailing < hot (cold not used in abstain decision here; just hot threshold)."""
    base_net = base_cost = 0.0
    rev_net = rev_cost = 0.0
    n_bet = 0
    n_hit5 = n_hit4 = 0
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
            if p["period_hit5"]: n_hit5 += 1
            if p["period_hit4plus"]: n_hit4 += 1
    base_roi = (base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0
    rev_roi = (rev_net + rev_cost) / rev_cost - 1 if rev_cost > 0 else 0
    return {
        "n_decisions": len(indices),
        "n_bet": n_bet,
        "n_abstain": len(indices) - n_bet,
        "base_roi": base_roi,
        "rev_roi": rev_roi,
        "diff": rev_roi - base_roi,
        "bet_hit5": n_hit5,
        "bet_hit4plus": n_hit4,
        "bet_hit5_rate": n_hit5 / n_bet if n_bet else 0,
        "bet_hit4plus_rate": n_hit4 / n_bet if n_bet else 0,
    }


def permutation_test_fixed(pp, indices, k, level, hot, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    nets = np.array([float(pp[i]["period_net"]) for i in indices])
    costs = np.array([float(pp[i]["n_tickets"]) * TICKET_COST for i in indices])
    rates = [trailing_rate(pp, i, k, level) for i in indices]
    bet_mask = np.array([r is None or r < hot for r in rates])
    n_bet = bet_mask.sum()
    if n_bet == 0 or n_bet == len(indices):
        return {"p_one_sided": 1.0, "p_two_sided": 1.0, "observed_diff": 0.0, "n_bet": int(n_bet)}
    base_roi = (nets.sum() + costs.sum()) / costs.sum() - 1
    rev_roi = (nets[bet_mask].sum() + costs[bet_mask].sum()) / costs[bet_mask].sum() - 1
    observed = rev_roi - base_roi
    perm_diffs = []
    n = len(indices)
    for _ in range(n_perm):
        m = np.zeros(n, dtype=bool)
        m[rng.choice(n, n_bet, replace=False)] = True
        p_rev = (nets[m].sum() + costs[m].sum()) / costs[m].sum() - 1
        perm_diffs.append(p_rev - base_roi)
    perm_diffs = np.array(perm_diffs)
    return {
        "observed_diff": float(observed),
        "n_bet": int(n_bet),
        "p_one_sided": float((perm_diffs >= observed).mean()),
        "p_two_sided": float((np.abs(perm_diffs) >= abs(observed)).mean()),
    }


def evaluate_combined(pp, indices, k, hot_h4: float, hot_h3: float):
    """Both K=50 hit4+ AND K=50 hit3+ must be cold to bet."""
    base_net = base_cost = 0.0
    rev_net = rev_cost = 0.0
    n_bet = 0
    n_hit5 = n_hit4 = 0
    for i in indices:
        p = pp[i]
        r4 = trailing_rate(pp, i, k, 4)
        r3 = trailing_rate(pp, i, k, 3)
        net = float(p["period_net"])
        cost = float(p["n_tickets"]) * TICKET_COST
        base_net += net
        base_cost += cost
        bet = (r4 is None or r4 < hot_h4) and (r3 is None or r3 < hot_h3)
        if bet:
            rev_net += net
            rev_cost += cost
            n_bet += 1
            if p["period_hit5"]: n_hit5 += 1
            if p["period_hit4plus"]: n_hit4 += 1
    base_roi = (base_net + base_cost) / base_cost - 1 if base_cost > 0 else 0
    rev_roi = (rev_net + rev_cost) / rev_cost - 1 if rev_cost > 0 else 0
    return {
        "n_bet": n_bet,
        "n_abstain": len(indices) - n_bet,
        "base_roi": base_roi,
        "rev_roi": rev_roi,
        "diff": rev_roi - base_roi,
        "bet_hit5": n_hit5,
        "bet_hit4plus": n_hit4,
        "bet_hit5_rate": n_hit5 / n_bet if n_bet else 0,
        "bet_hit4plus_rate": n_hit4 / n_bet if n_bet else 0,
    }


def permutation_test_combined(pp, indices, k, hot_h4, hot_h3, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    nets = np.array([float(pp[i]["period_net"]) for i in indices])
    costs = np.array([float(pp[i]["n_tickets"]) * TICKET_COST for i in indices])
    bet_mask = []
    for i in indices:
        r4 = trailing_rate(pp, i, k, 4)
        r3 = trailing_rate(pp, i, k, 3)
        bet_mask.append((r4 is None or r4 < hot_h4) and (r3 is None or r3 < hot_h3))
    bet_mask = np.array(bet_mask)
    n_bet = bet_mask.sum()
    if n_bet == 0 or n_bet == len(indices):
        return {"p_one_sided": 1.0, "p_two_sided": 1.0, "observed_diff": 0.0, "n_bet": int(n_bet)}
    base_roi = (nets.sum() + costs.sum()) / costs.sum() - 1
    rev_roi = (nets[bet_mask].sum() + costs[bet_mask].sum()) / costs[bet_mask].sum() - 1
    observed = rev_roi - base_roi
    perm_diffs = []
    n = len(indices)
    for _ in range(n_perm):
        m = np.zeros(n, dtype=bool)
        m[rng.choice(n, n_bet, replace=False)] = True
        p_rev = (nets[m].sum() + costs[m].sum()) / costs[m].sum() - 1
        perm_diffs.append(p_rev - base_roi)
    perm_diffs = np.array(perm_diffs)
    return {
        "observed_diff": float(observed),
        "n_bet": int(n_bet),
        "p_one_sided": float((perm_diffs >= observed).mean()),
        "p_two_sided": float((np.abs(perm_diffs) >= abs(observed)).mean()),
    }


def main():
    pp_path = OUT_DIR / "stage44_per_period.json"
    pp = json.loads(pp_path.read_text(encoding="utf-8"))
    print(f"loaded {len(pp)} periods")

    # OOS indices = idx 120..239
    indices = list(range(120, 240))

    # === Step 1: K sweep × hot sweep, fixed signal=hit4+ ===
    print("\n========== Step 1: K sweep × hot sweep (hit4+) on full OOS [120-239] ==========")
    print(f"{'K':<5} {'hot':<6} {'n_bet':<7} {'n_abs':<7} {'base_R':<10} {'rev_R':<10} "
          f"{'diff':<10} {'h4r':<8} {'h5r':<8} {'p_1s':<8}")
    print("-" * 100)
    step1 = []
    for k in [40, 45, 50, 55, 60]:
        for hot in [0.15, 0.17, 0.18, 0.20, 0.22, 0.25]:
            r = evaluate_fixed_thresh(pp, indices, k, 4, hot)
            if r["n_bet"] < 10:
                continue
            pt = permutation_test_fixed(pp, indices, k, 4, hot)
            print(f"{k:<5} {hot:<6} {r['n_bet']:<7} {r['n_abstain']:<7} "
                  f"{r['base_roi']:<+10.4f} {r['rev_roi']:<+10.4f} {r['diff']:<+10.4f} "
                  f"{r['bet_hit4plus_rate']:<8.4f} {r['bet_hit5_rate']:<8.4f} "
                  f"{pt['p_one_sided']:<8.4f}")
            step1.append({"k": k, "hot": hot, **r, "perm_p_one_sided": pt["p_one_sided"]})

    # === Step 2: Combined K=50 hit4+ AND hit3+ ===
    print("\n========== Step 2: Combined hit4+ AND hit3+ filter at K=50 ==========")
    print(f"{'hot_h4':<8} {'hot_h3':<8} {'n_bet':<7} {'n_abs':<7} {'base_R':<10} {'rev_R':<10} "
          f"{'diff':<10} {'h4r':<8} {'h5r':<8} {'p_1s':<8}")
    print("-" * 100)
    step2 = []
    for hh4 in [0.18, 0.20, 0.22, 0.25, 1.0]:  # 1.0 = always pass hit4+ filter
        for hh3 in [0.50, 0.55, 0.60, 0.65, 1.0]:
            r = evaluate_combined(pp, indices, 50, hh4, hh3)
            if r["n_bet"] < 10:
                continue
            pt = permutation_test_combined(pp, indices, 50, hh4, hh3)
            print(f"{hh4:<8} {hh3:<8} {r['n_bet']:<7} {r['n_abstain']:<7} "
                  f"{r['base_roi']:<+10.4f} {r['rev_roi']:<+10.4f} {r['diff']:<+10.4f} "
                  f"{r['bet_hit4plus_rate']:<8.4f} {r['bet_hit5_rate']:<8.4f} "
                  f"{pt['p_one_sided']:<8.4f}")
            step2.append({"hot_h4": hh4, "hot_h3": hh3, **r, "perm_p_one_sided": pt["p_one_sided"]})

    # === Step 3: Time-stability of K=50 hit4+ hot=0.20 ===
    print("\n========== Step 3: Time-stability check (K=50 hit4+, hot=0.20) ==========")
    # Split OOS indices [120-239] into 3 sub-windows of 40 each
    for label, sub in [("early", indices[:40]), ("mid", indices[40:80]), ("late", indices[80:])]:
        r = evaluate_fixed_thresh(pp, sub, 50, 4, 0.20)
        period_range = f"[{pp[sub[0]]['period']}-{pp[sub[-1]]['period']}]"
        print(f"  {label:<7} {period_range:<22} "
              f"n_bet={r['n_bet']:<3} base={r['base_roi']:<+8.4f} rev={r['rev_roi']:<+8.4f} "
              f"diff={r['diff']:<+8.4f} h4r={r['bet_hit4plus_rate']:.4f} h5r={r['bet_hit5_rate']:.4f}")

    # === Step 4: Per-decision detail for K=50 hit4+ hot=0.20 ===
    print("\n========== Step 4: Per-window bet/abstain summary (K=50 hit4+, hot=0.20) ==========")
    # Save detail
    detail = []
    for i in indices:
        p = pp[i]
        rate = trailing_rate(pp, i, 50, 4)
        bet = rate is None or rate < 0.20
        detail.append({
            "period": p["period"],
            "idx": i,
            "trailing_rate_K50_hit4+": rate,
            "bet": bet,
            "period_hit5": p["period_hit5"],
            "period_hit4plus": p["period_hit4plus"],
            "period_net": float(p["period_net"]),
        })

    # Summary by decade (10-period chunks)
    print(f"{'chunk':<12} {'n_bet':<6} {'n_abs':<6} {'bet_h4+':<8} {'bet_h5':<8}")
    for chunk_start in range(0, 120, 20):
        sub = detail[chunk_start:chunk_start + 20]
        bet_sub = [d for d in sub if d["bet"]]
        n_bet = len(bet_sub)
        h4 = sum(1 for d in bet_sub if d["period_hit4plus"]) / n_bet if n_bet else 0
        h5 = sum(1 for d in bet_sub if d["period_hit5"]) / n_bet if n_bet else 0
        print(f"[{sub[0]['period']}-{sub[-1]['period']}] {n_bet:<6} {len(sub)-n_bet:<6} {h4:<8.4f} {h5:<8.4f}")

    out = {
        "config": "stage44j_K50_hit4+_deepdive",
        "step1_K_x_hot_sweep": step1,
        "step2_combined_filter": step2,
        "per_decision_detail_K50_h4_hot0.20": detail,
    }
    out_path = OUT_DIR / "stage44j_k50_deepdive.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
