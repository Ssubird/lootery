"""Audit 01: ground-truth statistical structure of the Keno8 draw history.

Establishes what edge, if any, exists in the raw data before any model is applied.
Everything here is deliberately model-free and reproducible.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "data" / "raw" / "keno8_history.json"

MIN_N, MAX_N = 1, 80
K = 20  # numbers drawn per period


def load_draws() -> tuple[list[str], np.ndarray]:
    rows = json.loads(HIST.read_text(encoding="utf-8"))
    rows = sorted(rows, key=lambda r: int(r["period"]))
    periods = [str(r["period"]) for r in rows]
    mat = np.zeros((len(rows), MAX_N - MIN_N + 1), dtype=np.int8)
    for i, r in enumerate(rows):
        for n in r["numbers"]:
            mat[i, int(n) - MIN_N] = 1
    return periods, mat


def chi2_uniform(counts: np.ndarray) -> dict:
    total = counts.sum()
    expected = total / len(counts)
    stat = float(((counts - expected) ** 2 / expected).sum())
    df = len(counts) - 1
    # survival function without scipy: use gammaincc via math on chi2 -> normal approx + exact series
    p = chi2_sf(stat, df)
    return {"chi2": stat, "df": df, "p_value": p, "expected": float(expected)}


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of chi-square, via regularized incomplete gamma (series/continued fraction)."""
    if x <= 0:
        return 1.0
    a = df / 2.0
    z = x / 2.0
    if z < a + 1.0:
        # series for P(a,z); Q = 1-P
        term = 1.0 / a
        total = term
        n = 0
        while True:
            n += 1
            term *= z / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15 or n > 10000:
                break
        p_lower = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_lower))
    # continued fraction for Q(a,z)
    tiny = 1e-300
    b = z + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    q = math.exp(-z + a * math.log(z) - math.lgamma(a)) * h
    return max(0.0, min(1.0, q))


def pair_correlation(mat: np.ndarray) -> dict:
    """Are co-occurrences of number pairs at chance level? phi coefficient dispersion test."""
    n_draws = mat.shape[0]
    p = mat.mean(axis=0)
    # For each pair, empirical co-occurrence frequency
    gram = (mat.T.astype(np.float64) @ mat.astype(np.float64)) / n_draws
    iu = np.triu_indices(mat.shape[1], k=1)
    co = gram[iu]
    denom = (p[iu[0]] * p[iu[1]]) ** 0.5
    num = ((1 - p[iu[0]]) * (1 - p[iu[1]])) ** 0.5
    phi = (co - p[iu[0]] * p[iu[1]]) / (denom * num)
    sd_theory = 1.0 / math.sqrt(n_draws)
    return {
        "n_pairs": int(len(phi)),
        "phi_mean": float(phi.mean()),
        "phi_sd": float(phi.std(ddof=1)),
        "phi_sd_theory_under_null": sd_theory,
        "phi_max": float(phi.max()),
        "phi_min": float(phi.min()),
        "z_of_sd": float((phi.std(ddof=1) / sd_theory - 1.0) * math.sqrt(2 * len(phi))),
        "n_abs_phi_gt_3sd": int((np.abs(phi) > 3 * sd_theory).sum()),
        "expected_abs_phi_gt_3sd": float(len(phi) * 0.0027),
    }


def overlap_autocorrelation(mat: np.ndarray) -> dict:
    """Consecutive-draw overlap: how many numbers repeat from draw t to t+1."""
    n = mat.shape[0]
    overlaps = (mat[1:] * mat[:-1]).sum(axis=1)
    # expectation under independence: hypergeometric(K, K, 80) mean = K*K/80 = 5
    mu = K * K / (MAX_N - MIN_N + 1)
    var = K * (K / (MAX_N - MIN_N + 1)) * (1 - K / (MAX_N - MIN_N + 1)) * ((MAX_N - MIN_N + 1 - K) / (MAX_N - MIN_N + 1 - 1))
    z = (overlaps.mean() - mu) / math.sqrt(var / (n - 1))
    lag_corr = []
    for lag in range(1, 11):
        a = mat[:-lag].ravel().astype(np.float64)
        b = mat[lag:].ravel().astype(np.float64)
        lag_corr.append(float(np.corrcoef(a, b)[0, 1]))
    return {
        "mean_overlap": float(overlaps.mean()),
        "expected_overlap": float(mu),
        "z": float(z),
        "p_two_sided": float(2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))),
        "lag1_corr_flat": lag_corr[0],
        "lag_corr_flat_1_to_10": lag_corr,
    }


def per_number_gaps(mat: np.ndarray) -> dict:
    """Test gap/hazard structure: does waiting longer raise hit probability?"""
    n, m = mat.shape
    hazards = []
    for j in range(m):
        col = mat[:, j]
        idx = np.flatnonzero(col)
        if len(idx) < 3:
            continue
        gaps = np.diff(idx)
        hazards.append((gaps.mean(), gaps.std(ddof=1), len(gaps)))
    arr = np.array([[h[0], h[1], h[2]] for h in hazards])
    expected_gap = 1.0 / (K / MAX_N)
    return {
        "mean_gap_observed": float(arr[:, 0].mean()),
        "mean_gap_expected": expected_gap,
        "gap_sd_mean_observed": float(arr[:, 1].mean()),
        "gap_sd_expected_geometric": float(math.sqrt(1 - K / MAX_N) / (K / MAX_N)),
    }


def walk_forward_signal_tests(mat: np.ndarray, warmup: int = 400) -> dict:
    """Does any cheap predictor beat 25% per-number hit rate out of sample?

    Predictors are all causal (only past draws). For each we score mean hits in the
    selected top-20 per period, compared with the exact random expectation of 5.
    """
    n, m = mat.shape
    cum = np.cumsum(mat, axis=0)  # cum[t] = sum of draws 0..t inclusive
    results = {}

    def score(select_fn, name):
        hits = []
        for t in range(warmup, n - 1):
            hist = cum[t]
            sel = select_fn(hist, t)
            sel = np.asarray(sel)
            hits.append(int(mat[t + 1][sel].sum()))
        hits = np.array(hits)
        mu = hits.mean()
        # var of hypergeometric(80,20,20) = 20*0.25*0.75*(60/79) = 2.8481
        var = K * (K / MAX_N) * (1 - K / MAX_N) * ((MAX_N - K) / (MAX_N - 1))
        z = (mu - K * K / MAX_N) / math.sqrt(var / len(hits))
        results[name] = {
            "n": int(len(hits)),
            "mean_hits": float(mu),
            "lift": float(mu - K * K / MAX_N),
            "z": float(z),
            "p_one_sided": float(1 - 0.5 * (1 + math.erf(z / math.sqrt(2)))),
        }

    def top_k(hist, k, ascending=False):
        order = np.argsort(hist)
        return order[:k] if ascending else order[-k:]

    score(lambda h, t: top_k(h, K), "all_time_hottest")
    score(lambda h, t: top_k(h, K, ascending=True), "all_time_coldest")

    def last_window(h, t, w):
        lo = max(0, t - w + 1)
        return mat[lo : t + 1].sum(axis=0)

    for w in (30, 60, 120, 240):
        score(lambda h, t, w=w: top_k(last_window(h, t, w), K), f"hot_{w}")
        score(lambda h, t, w=w: top_k(last_window(h, t, w), K, ascending=True), f"cold_{w}")

    def overdue(h, t):
        # time since last appearance, largest = most overdue
        last = np.full(m, -1)
        for j in range(m):
            idx = np.flatnonzero(mat[: t + 1, j])
            if len(idx):
                last[j] = idx[-1]
        return np.argsort(-(t - last))[:K]

    score(overdue, "most_overdue")
    score(lambda h, t: np.argsort(t - np.array([np.flatnonzero(mat[:t+1, j])[-1] if mat[:t+1, j].any() else 0 for j in range(m)]))[:K], "most_recent")

    # moment-of-draw structural: predicted-by-mean-shift of numbers (nothing) -> control
    rng = np.random.default_rng(7)
    score(lambda h, t: rng.choice(m, size=K, replace=False), "random_control")
    return results


def main() -> None:
    periods, mat = load_draws()
    n_draws, m = mat.shape
    counts = mat.sum(axis=0)

    print(f"periods={n_draws} first={periods[0]} last={periods[-1]}")
    print(f"numbers_per_draw min={mat.sum(axis=1).min()} max={mat.sum(axis=1).max()} mean={mat.sum(axis=1).mean():.4f}")
    print(f"duplicate numbers within draw: {int((mat.sum(axis=1) != K).sum())}")
    print()
    print(f"per-number counts: min={counts.min()} max={counts.max()} mean={counts.mean():.2f} sd={counts.std(ddof=1):.2f}")
    print(f"theory sd under uniformity: {math.sqrt(n_draws * 0.25 * 0.75):.2f}")
    print("hottest:", [(int(j + 1), int(counts[j])) for j in np.argsort(-counts)[:10]])
    print("coldest:", [(int(j + 1), int(counts[j])) for j in np.argsort(counts)[:10]])
    print()
    print("chi2 uniformity:", json.dumps(chi2_uniform(counts), indent=2))
    print()
    print("pair correlation:", json.dumps(pair_correlation(mat), indent=2))
    print()
    print("overlap autocorrelation:", json.dumps(overlap_autocorrelation(mat), indent=2))
    print()
    print("gaps:", json.dumps(per_number_gaps(mat), indent=2))
    print()
    print("walk-forward signal tests:")
    for k, v in walk_forward_signal_tests(mat).items():
        print(f"  {k:>18}: n={v['n']:5d} mean={v['mean_hits']:.4f} lift={v['lift']:+.4f} z={v['z']:+.3f} p={v['p_one_sided']:.4f}")


if __name__ == "__main__":
    main()
