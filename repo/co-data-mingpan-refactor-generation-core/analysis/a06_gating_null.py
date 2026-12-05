"""Audit 06: is the "bet only on confident periods" lift real, or an artifact?

Audit 05 found the segment model itself is *below* the null (4.84-4.95 vs 5.00 for
every segment length), but gating on a trailing hit-rate produced top10% = 5.6333,
z = +2.91, p = 0.0018. If real, that is exactly the "阶段性调整" edge.

Two reasons to distrust the nominal z:

1. The confidence signal is ``mean(hits[t-30:t])`` -- a 30-period moving average of
   the very series being predicted. Consecutive values share 29/30 of their inputs,
   so the effective sample size is ~n/30, not n. A nominal z of +2.91 over 500
   periods is closer to +0.7 once that is accounted for.
2. The 10% cut is a *nested* selection (10% is inside 25% inside 50%), and the
   audit-05 multiple-comparison table accidentally omitted group C entirely.

The decisive test is a parametric bootstrap: generate i.i.d. uniform Keno8 draws,
run the *identical* pipeline (60-period segment model + trailing-30 confidence +
the same quantile gates), and see how large a gated lift arises with no signal
anywhere in the data. If +2.91 is routine under the null, the "edge" is the
procedure, not the draw.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POOL, DRAWN, TOP_K = 80, 20, 20
NULL_MEAN = TOP_K * DRAWN / POOL
P_HIT = DRAWN / POOL
NULL_SD = math.sqrt(TOP_K * P_HIT * (1 - P_HIT) * (POOL - DRAWN) / (POOL - 1))
SEED = 20261025
GATES = (0.5, 0.25, 0.1)
SEGMENT = 60
CONF_WINDOW = 30
TRAIL = 30


def simulate_universe(rng: np.random.Generator, n_periods: int, warmup: int) -> np.ndarray:
    """i.i.d. uniform Keno8 draws: exactly 20 distinct numbers of 80 per period."""
    total = n_periods + warmup
    mat = np.zeros((total, POOL), dtype=np.int8)
    for i in range(total):
        mat[i, rng.choice(POOL, size=DRAWN, replace=False)] = 1
    return mat


def gated_stats(mat: np.ndarray, test_start: int) -> dict[str, float]:
    """Run the segmented model plus trailing-confidence gating on one universe."""
    n = mat.shape[0]
    cum = np.cumsum(mat, axis=0).astype(np.float64)
    hits: list[int] = []
    for t in range(test_start, n):
        lo = max(0, t - SEGMENT)
        counts = cum[t - 1] - (cum[lo - 1] if lo > 0 else 0.0)
        alpha = counts + 15.0
        scores = DRAWN * alpha / alpha.sum()
        order = np.argsort(-scores)[:TOP_K]
        hits.append(int(mat[t][order].sum()))
    hits_arr = np.asarray(hits, dtype=np.float64)
    conf = np.full(hits_arr.size, NULL_MEAN)
    for i in range(TRAIL, hits_arr.size):
        conf[i] = hits_arr[i - TRAIL : i].mean()
    out: dict[str, float] = {"all_z": (hits_arr.mean() - NULL_MEAN) / (NULL_SD / math.sqrt(hits_arr.size))}
    valid = np.arange(TRAIL, hits_arr.size)
    for frac in GATES:
        cut = np.quantile(conf[valid], 1 - frac)
        sel = valid[conf[valid] >= cut]
        if sel.size == 0:
            continue
        chosen = hits_arr[sel]
        z = (chosen.mean() - NULL_MEAN) / (NULL_SD / math.sqrt(chosen.size))
        out[f"top{int(frac*100)}_mean"] = float(chosen.mean())
        out[f"top{int(frac*100)}_z"] = float(z)
    corr = float(np.corrcoef(conf[valid], hits_arr[valid])[0, 1])
    out["conf_corr"] = corr
    out["conf_corr_z_naive"] = corr * math.sqrt(valid.size)
    out["conf_corr_z_effective"] = corr * math.sqrt(max(1.0, valid.size / CONF_WINDOW))
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    n_test, warmup = 500, 120
    sims = 300
    print(f"parametric bootstrap: {sims} universes of pure i.i.d. uniform draws")
    print(f"pipeline: {SEGMENT}-period segment model + trailing-{TRAIL} confidence + quantile gates")
    print(f"null: top-{TOP_K} mean {NULL_MEAN}, sd {NULL_SD:.4f}")
    print()
    keys = [f"top{int(f*100)}_z" for f in GATES] + ["conf_corr_z_naive", "conf_corr_z_effective"]
    samples = {k: [] for k in keys}
    for _ in range(sims):
        mat = simulate_universe(rng, n_test, warmup)
        stats = gated_stats(mat, warmup)
        for k in keys:
            if k in stats:
                samples[k].append(stats[k])
    print(f"  {'statistic':<26}{'null mean':>10}{'null sd':>9}{'p95':>8}{'p99':>8}{'max':>8}")
    for k in keys:
        arr = np.asarray(samples[k], dtype=np.float64)
        if arr.size == 0:
            continue
        print(f"  {k:<26}{arr.mean():>10.3f}{arr.std(ddof=1):>9.3f}"
              f"{np.percentile(arr, 95):>8.2f}{np.percentile(arr, 99):>8.2f}{arr.max():>8.2f}")

    print()
    print("=" * 92)
    print("Compare with what audit 05 observed on the real history")
    print("=" * 92)
    observed = {"top50_z": 1.84, "top25_z": 1.74, "top10_z": 2.91}
    for k, value in observed.items():
        arr = np.asarray(samples.get(k, []), dtype=np.float64)
        if arr.size == 0:
            continue
        frac = float((arr >= value).mean())
        print(f"  {k}: observed z={value:+.2f}  |  null reaches it in {frac:.1%} of universes "
              f"(null p95={np.percentile(arr,95):.2f})")
    print()
    print("  If the observed z sits inside the null distribution's body, the gating")
    print("  'edge' is produced by the procedure (a 30-period moving average over a")
    print("  series of independent draws), not by information about the draw.")


if __name__ == "__main__":
    main()
