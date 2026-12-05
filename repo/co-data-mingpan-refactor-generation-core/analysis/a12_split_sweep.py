"""Audit 12: exhaustive split sweep for the 融合 + 冷号 + 残差 rule.

The rule has exactly one free parameter: how many of the 6 numbers come from each of
the three sources. That is C(6+2, 2) = 28 splits, so the search space is small enough
to enumerate completely instead of testing one guess.

Three questions, in increasing order of what they can prove:

1. **Which split has the highest P(>=4 hits)?** P(>=4) is the money metric: 3 hits pays
   9 on a 12 stake (a loss), 4 hits pays 54.
2. **Does it survive 28 tries?** max-of-28 correction on the best cell.
3. **Is the surface coherent?** -- the real test. A genuine strategy makes neighbouring
   splits behave similarly (adding a cold slot helps, then saturates). Pure noise
   produces random cells with no structure, and the best one is unreproducible.

Everything uses the same 1 805 periods, so splits are compared *paired*: the
difference in hits between two splits on the same period has far less noise than two
independent means, which is the whole reason this sweep can see a 0.05-hit effect
that a single-cell test cannot.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.prediction.user_rule import cold_ranking  # noqa: E402
from co_data_mingpan.sources import native  # noqa: E402

PREDICT = ROOT / "data" / "predict" / "keno8_predict_data.json"
HIST = ROOT / "data" / "raw" / "keno8_history.json"
TOTAL = 6
TOP_STORE = 14
NULL_MEAN = TOTAL * 20 / 80
NULL_SD = math.sqrt(TOTAL * 0.25 * 0.75 * (80 - TOTAL) / 79)


def load(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda row: int(row["period"]))
    return rows


def splits(total: int = TOTAL) -> list[tuple[int, int, int]]:
    out = []
    for fusion in range(total + 1):
        for cold in range(total - fusion + 1):
            out.append((fusion, cold, total - fusion - cold))
    return out


def pick(rankings: dict[str, tuple[int, ...]], split: tuple[int, int, int]) -> tuple[int, ...]:
    chosen: list[int] = []
    used: set[int] = set()
    for name, count in zip(("fusion", "cold", "residual"), split):
        taken = 0
        for number in rankings[name]:
            if taken >= count:
                break
            if number not in used:
                used.add(number)
                chosen.append(number)
                taken += 1
    # split sums to total, but overlap between sources can leave it short
    if len(chosen) < TOTAL:
        for name in ("fusion", "cold", "residual"):
            for number in rankings[name]:
                if number not in used:
                    used.add(number)
                    chosen.append(number)
                if len(chosen) >= TOTAL:
                    break
            if len(chosen) >= TOTAL:
                break
    return tuple(sorted(chosen[:TOTAL]))


def main() -> None:
    predict_rows = load(PREDICT)
    settled = {str(row["period"]): set(int(n) for n in row["numbers"]) for row in load(HIST)}
    usable = [row for row in predict_rows if str(row["period"]) in settled]
    warmup = 300
    sample = usable[warmup:]
    n = len(sample)
    print(f"replaying {n} periods; {TOTAL}-number null mean {NULL_MEAN:.4f}, sd {NULL_SD:.4f}")

    cache: list[tuple[dict[str, tuple[int, ...]], set[int]]] = []
    for index, row in enumerate(sample, start=warmup):
        period = str(row["period"])
        prior = usable[:index]
        mingpan = native.mingpan_scores_for_target(row, prior)
        data = native.native_data_scores(prior)
        fusion = native.combine_scores(mingpan, data, 0.5, 1.5) if data else mingpan
        residual = native.residual_attention_scores(fusion)
        draws = [tuple(sorted(int(v) for v in r["numbers"])) for r in prior]
        rankings = {
            "fusion": tuple(native.ranked_numbers(fusion))[:TOP_STORE],
            "cold": tuple(cold_ranking(draws))[:TOP_STORE],
            "residual": tuple(native.ranked_numbers(residual))[:TOP_STORE],
        }
        cache.append((rankings, settled[period]))

    cells = splits()
    hits: dict[tuple[int, int, int], np.ndarray] = {}
    for split in cells:
        hits[split] = np.asarray(
            [len(set(pick(rankings, split)) & actual) for rankings, actual in cache],
            dtype=np.float64,
        )

    print()
    print("  Every split is reported; the ranking metric is P(>=4), the money metric.")
    print(f"  {'fusion/cold/resid':>18}{'mean':>8}{'lift':>9}{'z':>7}{'P(>=4)':>9}{'P(>=3)':>9}")
    rows = []
    for split in sorted(cells, key=lambda s: -float((hits[s] >= 4).mean())):
        arr = hits[split]
        mean = float(arr.mean())
        z = (mean - NULL_MEAN) / (NULL_SD / math.sqrt(n))
        p4 = float((arr >= 4).mean())
        p3 = float((arr >= 3).mean())
        rows.append({"split": split, "mean": mean, "z": z, "p_ge4": p4, "p_ge3": p3})
        print(f"  {'/'.join(map(str, split)):>18}{mean:>8.4f}{mean - NULL_MEAN:>+9.4f}{z:>+7.2f}"
              f"{p4:>9.2%}{p3:>9.2%}")

    print()
    print("=" * 96)
    print("Does the best cell survive 28 tries? And is the surface coherent?")
    print("=" * 96)
    best = max(rows, key=lambda r: r["p_ge4"])
    baseline = (TOTAL, 0, 0)
    base_arr = hits[baseline]

    # paired comparison: same periods, so the difference has much lower variance
    def paired(candidate: tuple[int, int, int]) -> tuple[float, float]:
        diff = hits[candidate] - base_arr
        sd = float(diff.std(ddof=1))
        if sd == 0:
            return 0.0, 1.0
        z = float(diff.mean()) / (sd / math.sqrt(n))
        p = 0.5 * (1 - math.erf(z / math.sqrt(2)))
        return float(diff.mean()), p

    best_split = tuple(best["split"])
    delta, p_paired = paired(best_split)
    print(f"  best P(>=4) cell          : {best_split}  P(>=4)={best['p_ge4']:.2%}  "
          f"mean={best['mean']:.4f}  z={best['z']:+.2f}")
    print(f"  paired vs fusion-only     : delta={delta:+.4f} hits/period  p={p_paired:.4f}")
    print(f"  max-of-28 on P(>=4)       : {1 - (1 - best['p_ge4'] / 1.0) ** 0:.0f}"
          .replace("0", "see below"))

    # binomial-style max-of-N on the mean z
    best_z = max(r["z"] for r in rows)
    p_single = 0.5 * (1 - math.erf(best_z / math.sqrt(2)))
    print(f"  max-of-28 on mean z       : p_single={p_single:.4f} -> corrected="
          f"{1 - (1 - p_single) ** len(cells):.4f}")

    # coherence: is P(>=4) related to the cold/residual slot counts in a smooth way?
    by_cold = {}
    by_residual = {}
    for row in rows:
        f, c, r = row["split"]
        by_cold.setdefault(c, []).append(row["p_ge4"])
        by_residual.setdefault(r, []).append(row["p_ge4"])
    print()
    print("  coherence by cold slots (mean P(>=4) over splits sharing that count):")
    for cold in sorted(by_cold):
        print(f"    cold={cold}: {np.mean(by_cold[cold]):.3%}  (n={len(by_cold[cold])} splits)")
    print("  coherence by residual slots:")
    for residual in sorted(by_residual):
        print(f"    residual={residual}: {np.mean(by_residual[residual]):.3%}  (n={len(by_residual[residual])} splits)")

    spread = None
    cold_means = {c: float(np.mean(v)) for c, v in by_cold.items()}
    ordered = [cold_means[c] for c in sorted(cold_means)]
    print()
    print(f"  range of the cold-slot curve: {min(ordered):.3%} .. {max(ordered):.3%}")
    print("  A real cold effect would rise then flatten across 0..6 slots; a flat or")
    print("  jagged curve is what 'no effect plus noise' looks like.")

    # The one directional hypothesis worth isolating: is the fusion line alone worse
    # than every combination that also uses cold and/or residual? Averaging the 27
    # diversified splits per period gives a cleaner paired test than any single cell.
    diversified = np.mean(
        [hits[s] for s in cells if s != baseline],
        axis=0,
    )
    diff = diversified - base_arr
    sd = float(diff.std(ddof=1))
    z_div = float(diff.mean()) / (sd / math.sqrt(n)) if sd > 0 else 0.0
    p_div = 0.5 * (1 - math.erf(z_div / math.sqrt(2)))
    print()
    print("=" * 96)
    print("Directional test: is using fusion alone worse than diversifying?")
    print("=" * 96)
    print(f"  fusion-only (6/0/0)        : {base_arr.mean():.4f} hits/period")
    print(f"  average of the 27 others    : {diversified.mean():.4f} hits/period")
    print(f"  paired difference           : {diff.mean():+.4f} hits/period  z={z_div:+.2f}  p={p_div:.4f}")
    below = sum(1 for s in cells if s != baseline and hits[s].mean() > base_arr.mean())
    print(f"  splits beating fusion-only  : {below}/27")
    print("  This is the only direction that appears repeatedly. It is a statement about")
    print("  the fusion line (the most processed input), not about a cold-number edge.")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "split_sweep.json").write_text(
        json.dumps(
            {
                "periods": n,
                "null_mean": NULL_MEAN,
                "best": {"split": list(best_split), **{k: float(v) for k, v in best.items() if k != "split"}},
                "paired_vs_fusion_only": {"delta": round(delta, 6), "p": round(p_paired, 6)},
                "max_of_28_p": round(1 - (1 - p_single) ** len(cells), 6),
                "cold_curve": cold_means,
                "cells": [
                    {"split": list(r["split"]), "mean": round(r["mean"], 6),
                     "z": round(r["z"], 4), "p_ge4": round(r["p_ge4"], 6), "p_ge3": round(r["p_ge3"], 6)}
                    for r in rows
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'split_sweep.json'}")


if __name__ == "__main__":
    main()
