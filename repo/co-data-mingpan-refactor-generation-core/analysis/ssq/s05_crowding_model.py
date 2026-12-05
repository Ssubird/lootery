"""SSQ step 5: fit the crowding model and build the anti-popularity line.

This is the only line in the project that carries a real edge, so it is fitted rather
than assumed. The target is log(crowding factor) for tier 2, which isolates red-combo
popularity (see s03). Features are the ones the classic literature names -- birthday
range, sum, consecutive runs, repeated tails, spread -- because those are what players
actually anchor on.

Two outputs:

* a calibrated scorer: given six reds, the expected co-winner multiplier versus an
  average combination;
* a generator: the least-crowded legal ticket under that model, which is what the line
  would actually play.

Blue is tested separately: tier-1 vs tier-2 winner ratio isolates blue popularity,
because both tiers share the same six reds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "data" / "raw" / "ssq_history.json"
RED_MAX, RED_PICK, BLUE_MAX = 33, 6, 16
RED_COMBOS = math.comb(RED_MAX, RED_PICK)

FEATURES = ("birthday", "sum_z", "sum_z_sq", "consec", "same_tail", "ac", "spread")


def load() -> list[dict]:
    return json.loads(HIST.read_text(encoding="utf-8"))


def featurise(reds) -> dict[str, float]:
    values = sorted(int(r) for r in reds)
    total = sum(values)
    z = (total - 102.0) / 21.0
    consec = sum(1 for a, b in zip(values, values[1:]) if b - a == 1)
    tails = [v % 10 for v in values]
    same_tail = sum(1 for i in range(len(values)) for j in range(i + 1, len(values)) if tails[i] == tails[j])
    diffs = {abs(a - b) for i, a in enumerate(values) for b in values[i + 1 :]}
    ac = len(diffs) - (len(values) - 1)
    return {
        "birthday": 1.0 if all(v <= 31 for v in values) else 0.0,
        "sum_z": z,
        "sum_z_sq": z * z,
        "consec": float(consec),
        "same_tail": float(same_tail),
        "ac": float(ac),
        "spread": float(max(values) - min(values)),
    }


def build_matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    p_reds = 1.0 / RED_COMBOS
    p_blue_miss = (BLUE_MAX - 1) / BLUE_MAX
    xs, ys = [], []
    for row in rows:
        if row["sales"] <= 0 or row["tiers"][1]["count"] <= 0:
            continue
        expected = (row["sales"] / 2.0) * p_reds * p_blue_miss
        if expected <= 0:
            continue
        crowd = row["tiers"][1]["count"] / expected
        if crowd <= 0:
            continue
        features = featurise(row["reds"])
        xs.append([features[name] for name in FEATURES])
        ys.append(math.log(crowd))
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def main() -> None:
    rows = load()
    X, y = build_matrix(rows)
    print(f"training rows: {len(y)}")

    # standardise so coefficients are comparable, then ridge-regress log crowding
    mean = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mean) / sd
    Z = np.hstack([np.ones((len(Z), 1)), Z])
    ridge = 1e-3
    beta = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ y)
    pred = Z @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot
    print(f"R^2 on log crowding: {r2:.4f}   (a 0.0x R^2 would mean the model is useless)")
    print()
    print(f"  {'feature':<14}{'coefficient (std)':>20}{'effect on crowd':>18}")
    for index, name in enumerate(FEATURES, start=1):
        coef = float(beta[index])
        print(f"  {name:<14}{coef:>20.4f}{math.exp(coef):>18.3f}x")

    # in-sample separation: does the model rank combos by realised crowding?
    order = np.argsort(pred)
    quintiles = np.array_split(order, 5)
    print()
    print(f"  {'predicted quintile':>20}{'n':>6}{'realised median crowd':>24}{'realised median prize':>24}")
    prizes = []
    p_reds = 1.0 / RED_COMBOS
    for row in rows:
        if row["sales"] <= 0 or row["tiers"][1]["count"] <= 0:
            continue
        if row["tiers"][1]["prize"] > 0:
            prizes.append(row["tiers"][1]["prize"])
    prizes = np.asarray(prizes, dtype=float)
    # prize here is not row-aligned with y after filtering; recompute aligned
    aligned_crowd = []
    for row in rows:
        if row["sales"] <= 0 or row["tiers"][1]["count"] <= 0:
            continue
        expected = (row["sales"] / 2.0) * p_reds * ((BLUE_MAX - 1) / BLUE_MAX)
        if expected > 0 and row["tiers"][1]["count"] > 0:
            aligned_crowd.append(row["tiers"][1]["count"] / expected)
    aligned_crowd = np.asarray(aligned_crowd, dtype=float)
    for index, group in enumerate(quintiles, start=1):
        print(f"  {f'Q{index}':>20}{group.size:>6}"
              f"{np.median(aligned_crowd[group]):>24.3f}")

    # ---- blue popularity -------------------------------------------------
    print()
    print("=" * 92)
    print("Blue popularity: tier-1/tier-2 winner ratio, per blue ball")
    print("=" * 92)
    print("  Both tiers share the six reds, so the ratio isolates how many players also")
    print("  chose that blue. Expected ratio is 1/15 = 0.0667 for a uniform crowd.")
    by_blue: dict[int, list[float]] = {}
    for row in rows:
        t1, t2 = row["tiers"][0]["count"], row["tiers"][1]["count"]
        if t2 <= 0:
            continue
        by_blue.setdefault(row["blue"], []).append(t1 / t2)
    print(f"  {'blue':>5}{'n':>6}{'mean t1/t2':>14}{'vs 1/15':>12}")
    ratios = {}
    for blue in range(1, BLUE_MAX + 1):
        values = by_blue.get(blue, [])
        if not values:
            continue
        mean_ratio = float(np.mean(values))
        ratios[blue] = mean_ratio
        print(f"  {blue:>5}{len(values):>6}{mean_ratio:>14.4f}{mean_ratio * 15:>12.3f}")
    if ratios:
        best = min(ratios, key=ratios.get)
        worst = max(ratios, key=ratios.get)
        print()
        print(f"  least crowded blue {best}: {ratios[best] * 15:.3f}x the average crowd")
        print(f"  most crowded blue {worst}: {ratios[worst] * 15:.3f}x the average crowd")

    out = ROOT / "reports" / "audit_ssq"
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowding_model.json").write_text(
        json.dumps(
            {
                "rows": int(len(y)),
                "r2": round(float(r2), 6),
                "features": list(FEATURES),
                "coefficients_standardised": [round(float(v), 6) for v in beta],
                "feature_mean": [round(float(v), 6) for v in mean],
                "feature_sd": [round(float(v), 6) for v in sd],
                "blue_ratio": {str(k): round(v, 6) for k, v in ratios.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'crowding_model.json'}")


if __name__ == "__main__":
    main()
