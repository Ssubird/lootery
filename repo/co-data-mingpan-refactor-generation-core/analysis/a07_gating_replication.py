"""Audit 07: does the "confident period" lift replicate on independent windows?

Audit 05 found top-10% gated hits = 5.6333 (z = +2.91) on the last 500 periods.
Audit 06 showed the gating statistic's null is close to N(0,1) (sd ~1.0) and that
2.91 exceeded the maximum of 300 pure-noise universes (2.62). Unusual -- so it has
to be tested the only way that settles it: **replication on windows it was not
found on**, plus a much larger null.

If the effect is real, the same procedure must be elevated on disjoint windows. If
it only appears on the window where it was discovered, it is a selected extreme,
and the correct number to quote is the max-of-N corrected one.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from a06_gating_null import (
    CONF_WINDOW,
    GATES,
    NULL_MEAN,
    NULL_SD,
    POOL,
    SEGMENT,
    TOP_K,
    TRAIL,
    gated_stats,
    simulate_universe,
)

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "data" / "raw" / "keno8_history.json"
SEED = 20261025
WINDOW = 500


def load() -> np.ndarray:
    rows = json.loads(HIST.read_text(encoding="utf-8"))
    rows.sort(key=lambda r: int(r["period"]))
    mat = np.zeros((len(rows), POOL), dtype=np.int8)
    for i, r in enumerate(rows):
        for n in r["numbers"]:
            mat[i, int(n) - 1] = 1
    return mat


def main() -> None:
    mat = load()
    n = mat.shape[0]
    starts = [n - WINDOW, n - 2 * WINDOW, n - 3 * WINDOW]
    starts = [s for s in starts if s >= 200]
    print(f"history {n} periods; testing {len(starts)} windows of {WINDOW}")
    print(f"windows (test range): {[(s, s + WINDOW) for s in starts]}")
    print()

    print("=" * 96)
    print("Replication on independent windows")
    print("=" * 96)
    print(f"  {'window':<14}{'gate':>7}{'n_sel':>7}{'mean_hits':>11}{'z':>8}{'null-p':>9}")
    per_window: dict[int, dict] = {}
    for start in starts:
        stats = gated_stats(mat, start)
        per_window[start] = stats
        for frac in GATES:
            key = f"top{int(frac*100)}"
            if f"{key}_z" not in stats:
                continue
            n_sel = int(round(WINDOW * frac))
            print(f"  {start:<14}{key:>7}{n_sel:>7}{stats[key+'_mean']:>11.4f}{stats[key+'_z']:>+8.2f}{'':>9}")
        print()

    # null for the same statistic, same window length
    rng = np.random.default_rng(SEED)
    sims = 800
    samples = {f"top{int(f*100)}_z": [] for f in GATES}
    for _ in range(sims):
        universe = simulate_universe(rng, WINDOW, 120)
        stats = gated_stats(universe, 120)
        for key in samples:
            if key in stats:
                samples[key].append(stats[key])

    print("=" * 96)
    print(f"Null from {sims} i.i.d. universes, and where each observation sits")
    print("=" * 96)
    print(f"  {'gate':<8}{'null mean':>10}{'null sd':>9}{'p95':>8}{'p99':>8}{'observed':>10}{'null p':>9}")
    for frac in GATES:
        key = f"top{int(frac*100)}_z"
        arr = np.asarray(samples[key], dtype=np.float64)
        obs = [per_window[s].get(key) for s in starts if key in per_window[s]]
        obs_str = " ".join(f"{v:+.2f}" for v in obs) if obs else "-"
        p = float((arr >= max(obs)).mean()) if obs else float("nan")
        print(f"  {key:<8}{arr.mean():>10.3f}{arr.std(ddof=1):>9.3f}{np.percentile(arr,95):>8.2f}"
              f"{np.percentile(arr,99):>8.2f}{obs_str:>10}{p:>9.4f}")

    print()
    print("=" * 96)
    print("Verdict inputs")
    print("=" * 96)
    key = "top10_z"
    arr = np.asarray(samples[key], dtype=np.float64)
    obs = [per_window[s].get(key) for s in starts if key in per_window[s]]
    positive = [v for v in obs if v is not None and v > 0]
    print(f"  windows tested                : {len(obs)}")
    print(f"  windows with positive z       : {len(positive)}")
    print(f"  observed z                    : {['%+.2f' % v for v in obs]}")
    print(f"  null p95 / p99                : {np.percentile(arr,95):.2f} / {np.percentile(arr,99):.2f}")
    print(f"  fraction of real windows above null p95: "
          f"{sum(1 for v in obs if v > np.percentile(arr,95))}/{len(obs)}")
    print()
    print("  Reading: an effect that only exists on the discovery window is a")
    print("  selected extreme. Replication on the other windows is the test, and a")
    print("  minority of windows above p95 is what pure search produces.")


if __name__ == "__main__":
    main()
