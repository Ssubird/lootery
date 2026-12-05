"""Stage44b — Paired bootstrap test (strategy vs baseline difference)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PAYOUTS = {5: 1000, 4: 20, 3: 3}
TICKET_COST = 2.0


def load_per_period(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_roi(periods: list[dict], strategy_field: str | None) -> float:
    """If strategy_field is None: baseline (always). Else use that bool field."""
    net = 0.0
    cost = 0.0
    for p in periods:
        bet = True if strategy_field is None else bool(p.get(strategy_field, False))
        if bet:
            net += float(p["period_net"])
            cost += float(p["n_tickets"]) * TICKET_COST
    if cost <= 0:
        return 0.0
    return (net + cost) / cost - 1


def paired_bootstrap_diff(
    periods: list[dict], strategy_field: str, n_bootstrap: int = 5000, block_size: int = 5,
) -> dict:
    """Resample periods with block size, compute (strategy_ROI - baseline_ROI)
       on each bootstrap sample. One-sided p-value: P(diff <= 0)."""
    n = len(periods)
    rng = np.random.default_rng(42)
    diffs = []
    n_blocks = max(1, n // block_size)
    for _ in range(n_bootstrap):
        idxs = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        sample = []
        for s in idxs:
            sample.extend(periods[int(s):int(s) + block_size])
        base_roi = compute_roi(sample, None)
        strat_roi = compute_roi(sample, strategy_field)
        diffs.append(strat_roi - base_roi)
    diffs = np.array(diffs)
    p_one_sided = float((diffs <= 0).mean())
    return {
        "diff_p05": float(np.percentile(diffs, 5)),
        "diff_p50": float(np.percentile(diffs, 50)),
        "diff_p95": float(np.percentile(diffs, 95)),
        "p_value_one_sided": p_one_sided,
        "mean_diff": float(diffs.mean()),
        "n_bootstrap": n_bootstrap,
    }


def main():
    pp_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44_per_period.json"
    periods = load_per_period(pp_path)
    print(f"loaded {len(periods)} periods")
    # filter to periods with trailing rate available
    periods_with_trailing = [p for p in periods if p.get("trailing_rate") is not None]
    print(f"with trailing: {len(periods_with_trailing)}")

    base_roi = compute_roi(periods_with_trailing, None)
    rev_roi = compute_roi(periods_with_trailing, "bet_reversion")
    strict_roi = compute_roi(periods_with_trailing, "bet_strict")
    print(f"\nObserved ROI (on {len(periods_with_trailing)} periods with trailing):")
    print(f"  baseline_always:   {base_roi:+.4f}")
    print(f"  reversion:         {rev_roi:+.4f} (diff vs base: {rev_roi - base_roi:+.4f})")
    print(f"  reversion_strict:  {strict_roi:+.4f} (diff vs base: {strict_roi - base_roi:+.4f})")

    print("\n=== Paired bootstrap: reversion vs baseline ===")
    rev_test = paired_bootstrap_diff(periods_with_trailing, "bet_reversion")
    print(f"  diff 90% CI: [{rev_test['diff_p05']:+.4f}, {rev_test['diff_p95']:+.4f}]")
    print(f"  median diff: {rev_test['diff_p50']:+.4f}")
    print(f"  p-value (one-sided, H1: reversion > base): {rev_test['p_value_one_sided']:.4f}")

    print("\n=== Paired bootstrap: reversion_strict vs baseline ===")
    strict_test = paired_bootstrap_diff(periods_with_trailing, "bet_strict")
    print(f"  diff 90% CI: [{strict_test['diff_p05']:+.4f}, {strict_test['diff_p95']:+.4f}]")
    print(f"  median diff: {strict_test['diff_p50']:+.4f}")
    print(f"  p-value (one-sided, H1: strict > base): {strict_test['p_value_one_sided']:.4f}")

    # Save
    out_path = ROOT / "reports" / "experiments" / "v76_stage44_short_term_reversion_roi_20260520" / "stage44b_paired_bootstrap.json"
    out_path.write_text(json.dumps({
        "n_periods_with_trailing": len(periods_with_trailing),
        "observed_roi": {"baseline": base_roi, "reversion": rev_roi, "reversion_strict": strict_roi},
        "paired_bootstrap_reversion": rev_test,
        "paired_bootstrap_strict": strict_test,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
