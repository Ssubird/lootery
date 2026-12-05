"""SSQ step 6: out-of-sample validation of the crowding model, and the RTP it buys.

s05 fitted on all 3 430 periods, so its quintile spread is in-sample and must be
discounted. This splits the history in two and asks the only question that matters:

    fit the crowding model on the first half, then check whether the SECOND half's
    combinations that the model calls "uncrowded" really did attract fewer co-winners.

If the quintile ordering survives on unseen data, the edge is real and its size is
whatever the out-of-sample spread says. If it collapses, s05 was fitting quirks.

Then the achievable RTP is recomputed with out-of-sample multipliers per tier:

    RTP = tier1_rtp * m1 + tier2_rtp * m2 + fixed_rtp
    m1 = red_crowd_multiplier * blue_crowd_multiplier   (tier 1 needs reds AND blue)
    m2 = red_crowd_multiplier                           (tier 2 needs reds only)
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
P_BLUE_MISS = (BLUE_MAX - 1) / BLUE_MAX
FEATURES = ("birthday", "sum_z", "sum_z_sq", "consec", "same_tail", "ac", "spread")
TIER_RTP = {"tier1": 0.1781, "tier2": 0.0724, "fixed": 0.2403}


def load() -> list[dict]:
    return json.loads(HIST.read_text(encoding="utf-8"))


def featurise(reds) -> list[float]:
    values = sorted(int(r) for r in reds)
    total = sum(values)
    z = (total - 102.0) / 21.0
    consec = sum(1 for a, b in zip(values, values[1:]) if b - a == 1)
    tails = [v % 10 for v in values]
    same_tail = sum(1 for i in range(len(values)) for j in range(i + 1, len(values)) if tails[i] == tails[j])
    ac = len({abs(a - b) for i, a in enumerate(values) for b in values[i + 1 :]}) - (len(values) - 1)
    return [
        1.0 if all(v <= 31 for v in values) else 0.0,
        z,
        z * z,
        float(consec),
        float(same_tail),
        float(ac),
        float(max(values) - min(values)),
    ]


def records(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        if row["sales"] <= 0 or row["tiers"][1]["count"] <= 0:
            continue
        expected = (row["sales"] / 2.0) * (1.0 / RED_COMBOS) * P_BLUE_MISS
        if expected <= 0:
            continue
        out.append(
            {
                "features": featurise(row["reds"]),
                "bright": row["blue"],
                "crowd": row["tiers"][1]["count"] / expected,
                "t1": row["tiers"][0]["count"],
                "t2": row["tiers"][1]["count"],
            }
        )
    return out


def fit(rows: list[dict]) -> dict:
    X = np.asarray([r["features"] for r in rows], dtype=float)
    y = np.log(np.asarray([r["crowd"] for r in rows], dtype=float))
    mean, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mean) / sd])
    beta = np.linalg.solve(Z.T @ Z + 1e-3 * np.eye(Z.shape[1]), Z.T @ y)
    blue = {}
    for blue_ball in range(1, BLUE_MAX + 1):
        ratios = [r["t1"] / r["t2"] for r in rows if r["bright"] == blue_ball and r["t2"] > 0]
        if len(ratios) >= 10:
            blue[blue_ball] = float(np.mean(ratios)) * BLUE_MAX
    return {"beta": beta, "mean": mean, "sd": sd, "blue": blue}


def predict(model: dict, rows: list[dict]) -> np.ndarray:
    X = np.asarray([r["features"] for r in rows], dtype=float)
    Z = np.hstack([np.ones((len(X), 1)), (X - model["mean"]) / model["sd"]])
    return Z @ model["beta"]


def main() -> None:
    rows = load()
    half = len(rows) // 2
    train_rows, test_rows = rows[:half], rows[half:]
    train, test = records(train_rows), records(test_rows)
    print(f"train {len(train)} periods ({train_rows[0]['period']}..{train_rows[-1]['period']})")
    print(f"test  {len(test)} periods ({test_rows[0]['period']}..{test_rows[-1]['period']})")

    model = fit(train)
    pred = predict(model, test)
    crowd = np.asarray([r["crowd"] for r in test], dtype=float)

    print()
    print("=" * 92)
    print("1. Does the crowding model hold on unseen periods?")
    print("=" * 92)
    order = np.argsort(pred)
    groups = np.array_split(order, 5)
    print(f"  {'predicted quintile':>20}{'n':>6}{'OOS median crowd':>20}{'vs Q3':>10}")
    medians = []
    for index, group in enumerate(groups, start=1):
        med = float(np.median(crowd[group]))
        medians.append(med)
        print(f"  {f'Q{index}':>20}{group.size:>6}{med:>20.3f}{med / medians[0]:>10.3f}")
    spread = medians[0] / medians[-1]
    monotone = all(medians[i] <= medians[i + 1] for i in range(4))
    print()
    print(f"  Q1/Q5 crowd spread = {spread:.3f}x   monotone: {monotone}")
    print("  (Q1 is what the model calls least crowded; a ratio near 1.0 means no edge)")

    print()
    print("=" * 92)
    print("2. Blue popularity, out of sample")
    print("=" * 92)
    blue_train = model["blue"]
    blue_test = {}
    for blue_ball in range(1, BLUE_MAX + 1):
        ratios = [r["t1"] / r["t2"] for r in test if r["bright"] == blue_ball and r["t2"] > 0]
        if len(ratios) >= 10:
            blue_test[blue_ball] = float(np.mean(ratios)) * BLUE_MAX
    common = sorted(set(blue_train) & set(blue_test))
    if common:
        a = np.array([blue_train[b] for b in common])
        c = np.array([blue_test[b] for b in common])
        corr = float(np.corrcoef(a, c)[0, 1])
        print(f"  rank agreement between halves over {len(common)} blues: r = {corr:+.3f}")
        best = min(common, key=lambda b: blue_train[b])
        worst = max(common, key=lambda b: blue_train[b])
        print(f"  train-least-crowded blue {best}: train {blue_train[best]:.3f}x -> test {blue_test[best]:.3f}x")
        print(f"  train-most-crowded  blue {worst}: train {blue_train[worst]:.3f}x -> test {blue_test[worst]:.3f}x")

    print()
    print("=" * 92)
    print("3. RTP with out-of-sample multipliers")
    print("=" * 92)
    # A crowd ratio below 1 means fewer co-winners, so the *payout* multiplier is its
    # reciprocal. Getting this direction wrong turns a real gain into a fake loss.
    red_crowd_ratio = medians[0] / medians[-1]      # least vs most crowded quintile
    red_payout = 1.0 / red_crowd_ratio
    blue_best = min(blue_test, key=blue_test.get) if blue_test else None
    blue_worst = max(blue_test, key=blue_test.get) if blue_test else None
    blue_crowd_ratio = (blue_test[blue_best] / blue_test[blue_worst]) if blue_test else 1.0
    blue_payout = 1.0 / blue_crowd_ratio
    m2 = red_payout
    m1 = red_payout * blue_payout
    rtp_base = sum(TIER_RTP.values())
    rtp_best = TIER_RTP["tier1"] * m1 + TIER_RTP["tier2"] * m2 + TIER_RTP["fixed"]
    print(f"  red  crowd ratio  (least/most crowded quintile) : {red_crowd_ratio:.3f}x "
          f"-> payout x{red_payout:.3f}")
    print(f"  blue crowd ratio  (least/most crowded blue)     : {blue_crowd_ratio:.3f}x "
          f"-> payout x{blue_payout:.3f}")
    print(f"  tier-2 payout multiplier m2 = red               : {m2:.3f}x")
    print(f"  tier-1 payout multiplier m1 = red x blue        : {m1:.3f}x")
    print(f"  (best blue {blue_best}, worst blue {blue_worst} out of sample)")
    print()
    print(f"  RTP, average player : {rtp_base:.2%}")
    print(f"  RTP, best observed  : {rtp_best:.2%}  ({(rtp_best / rtp_base - 1) * 100:+.1f}% relative)")
    print(f"  per 2-yuan ticket   : {2 * rtp_base:.4f} -> {2 * rtp_best:.4f} 元")
    if rtp_best >= 1.0:
        print()
        print("  NOTE: this clears 1.0, which would imply a profitable strategy. Treat it as an")
        print("  upper bound: it compares extreme quintiles, i.e. a best-case selection.")
    else:
        print(f"  Still {(1 - rtp_best):.2%} negative per yuan -- real gain, not a profitable game.")

    out = ROOT / "reports" / "audit_ssq"
    out.mkdir(parents=True, exist_ok=True)
    (out / "oos_validation.json").write_text(
        json.dumps(
            {
                "train_periods": len(train),
                "test_periods": len(test),
                "oos_quintile_medians": [round(v, 4) for v in medians],
                "oos_spread": round(float(red_crowd_ratio), 4),
                "oos_monotone": bool(monotone),
                "red_payout_multiplier": round(float(red_payout), 4),
                "blue_payout_multiplier": round(float(blue_payout), 4),
                "rtp_base": round(float(rtp_base), 6),
                "rtp_best": round(float(rtp_best), 6),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'oos_validation.json'}")


if __name__ == "__main__":
    main()
