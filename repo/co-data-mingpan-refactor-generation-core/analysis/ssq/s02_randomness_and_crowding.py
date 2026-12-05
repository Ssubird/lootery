"""SSQ step 2: is the draw random, and does crowding actually cost money?

Three questions:

1. **Is the draw i.i.d. uniform?** Reds are 6 of 33, blue 1 of 16. Chi-square on the
   marginals, plus serial overlap and gap structure, exactly as for Keno8.

2. **Can crowding be predicted from the combination?** Tier-2 winners (6 reds, blue
   missed) depend *only* on how many people bought those exact 6 reds, so tier-2 winner
   counts isolate red-combination popularity with no blue confound. Normalising by sales
   gives a crowding factor per period, which we can regress on combination features.

3. **Does crowding cost money?** If per-winner tier-1 prize falls as winner count rises
   (controlling for the pool), then avoiding crowded combinations raises expected EV --
   the one strategy 双色球 genuinely allows, because tiers 1 and 2 are pari-mutuel.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "data" / "raw" / "ssq_history.json"
RED_MAX, RED_PICK, BLUE_MAX = 33, 6, 16
RED_COMBOS = math.comb(RED_MAX, RED_PICK)      # 1,107,568
TOTAL_OUTCOMES = RED_COMBOS * BLUE_MAX         # 17,721,088


def load() -> list[dict]:
    return json.loads(HIST.read_text(encoding="utf-8"))


def chi2_sf(x: float, df: int) -> float:
    if x <= 0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    if z < a + 1.0:
        term = 1.0 / a
        total = term
        n = 0
        while True:
            n += 1
            term *= z / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-15 or n > 10000:
                break
        return max(0.0, min(1.0, 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a))))
    tiny = 1e-300
    b, c, d = z + 1.0 - a, 1.0 / tiny, 1.0 / (z + 1.0 - a)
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
    return max(0.0, min(1.0, math.exp(-z + a * math.log(z) - math.lgamma(a)) * h))


def features(reds: list[int]) -> dict[str, float]:
    total = sum(reds)
    consec = sum(1 for a, b in zip(reds, reds[1:]) if b - a == 1)
    tails = [r % 10 for r in reds]
    same_tail = sum(1 for i in range(6) for j in range(i + 1, 6) if tails[i] == tails[j])
    diffs = {abs(a - b) for i, a in enumerate(reds) for b in reds[i + 1 :]}
    ac = len(diffs) - 5
    return {
        "sum_z": (total - 102.0) / 21.0,
        "consec": float(consec),
        "same_tail": float(same_tail),
        "ac": float(ac),
        "all_birthday": 1.0 if all(r <= 31 for r in reds) else 0.0,
        "over31": float(sum(1 for r in reds if r > 31)),
        "min_red": float(min(reds)),
        "max_red": float(max(reds)),
        "all_small": 1.0 if max(reds) <= 20 else 0.0,
    }


def main() -> None:
    rows = load()
    n = len(rows)
    print(f"{n} periods, {rows[0]['period']} .. {rows[-1]['period']}")

    # ---- 1. randomness -------------------------------------------------
    red_counts = np.zeros(RED_MAX + 1)
    blue_counts = np.zeros(BLUE_MAX + 1)
    for row in rows:
        for r in row["reds"]:
            red_counts[r] += 1
        blue_counts[row["blue"]] += 1
    red_counts, blue_counts = red_counts[1:], blue_counts[1:]

    exp_red = n * RED_PICK / RED_MAX
    chi_red = float(((red_counts - exp_red) ** 2 / exp_red).sum())
    exp_blue = n / BLUE_MAX
    chi_blue = float(((blue_counts - exp_blue) ** 2 / exp_blue).sum())
    print()
    print("=" * 92)
    print("1. Randomness")
    print("=" * 92)
    print(f"  red  marginal  chi2={chi_red:.2f} df={RED_MAX - 1} p={chi2_sf(chi_red, RED_MAX - 1):.4f}"
          f"  (expect {n * RED_PICK / RED_MAX:.1f} per ball, observed {red_counts.min():.0f}..{red_counts.max():.0f})")
    print(f"  blue marginal  chi2={chi_blue:.2f} df={BLUE_MAX - 1} p={chi2_sf(chi_blue, BLUE_MAX - 1):.4f}"
          f"  (expect {exp_blue:.1f} per ball, observed {blue_counts.min():.0f}..{blue_counts.max():.0f})")

    overlaps = [len(set(rows[i]["reds"]) & set(rows[i - 1]["reds"])) for i in range(1, n)]
    mu = RED_PICK * RED_PICK / RED_MAX
    var = RED_PICK * (RED_PICK / RED_MAX) * (1 - RED_PICK / RED_MAX) * (RED_MAX - RED_PICK) / (RED_MAX - 1)
    z_ov = (np.mean(overlaps) - mu) / math.sqrt(var / len(overlaps))
    print(f"  consecutive-period red overlap: {np.mean(overlaps):.4f} vs {mu:.4f} expected, z={z_ov:+.2f}")

    # ---- 2. crowding ---------------------------------------------------
    print()
    print("=" * 92)
    print("2. Can red-combination crowding be predicted?  (tier-2 winners isolate reds)")
    print("=" * 92)
    p_reds = 1.0 / RED_COMBOS
    p_blue_miss = (BLUE_MAX - 1) / BLUE_MAX
    records = []
    for row in rows:
        tiers = row["tiers"]
        if row["sales"] <= 0 or tiers[1]["count"] <= 0:
            continue
        tickets = row["sales"] / 2.0
        expected = tickets * p_reds * p_blue_miss
        if expected <= 0:
            continue
        records.append(
            {
                "period": row["period"],
                "crowd2": tiers[1]["count"] / expected,
                "crowd1": (tiers[0]["count"] / (tickets * p_reds * (1.0 / BLUE_MAX))) if tiers[0]["count"] > 0 else None,
                "winners1": tiers[0]["count"],
                "prize1": tiers[0]["prize"],
                "pool": row["pool"],
                "sales": row["sales"],
                **features(row["reds"]),
            }
        )
    print(f"  usable periods: {len(records)}")
    crowd = np.array([r["crowd2"] for r in records])
    print(f"  crowding factor (actual/expected tier-2 winners): median {np.median(crowd):.3f}, "
          f"p10 {np.percentile(crowd, 10):.3f}, p90 {np.percentile(crowd, 90):.3f}, "
          f"max {crowd.max():.2f}")
    print()
    print(f"  {'feature':<16}{'group':>22}{'n':>6}{'median crowd':>15}{'ratio vs rest':>15}")
    for name in ("all_birthday", "all_small", "consec", "same_tail", "over31", "sum_z", "ac", "min_red"):
        values = np.array([r[name] for r in records])
        if name in ("all_birthday", "all_small"):
            groups = [(f"{name}=1", values == 1), (f"{name}=0", values == 0)]
        elif name in ("consec", "same_tail", "over31"):
            groups = [(f"{name}=0", values == 0), (f"{name}>=1", values >= 1)]
        elif name == "ac":
            groups = [(f"{name}<=5", values <= 5), (f"{name}>5", values > 5)]
        else:
            median = np.median(values)
            groups = [(f"low {name}", values <= median), (f"high {name}", values > median)]
        for label, mask in groups:
            if mask.sum() < 30:
                continue
            med = float(np.median(crowd[mask]))
            rest = float(np.median(crowd[~mask])) if (~mask).sum() else float("nan")
            print(f"  {name:<16}{label:>22}{int(mask.sum()):>6}{med:>15.3f}{med / rest:>15.3f}")

    # ---- 3. does crowding cost money? ----------------------------------
    print()
    print("=" * 92)
    print("3. Does crowding cost money?  tier-1 prize vs winner count")
    print("=" * 92)
    hit = [r for r in records if r["winners1"] > 0 and r["prize1"] > 0]
    winners = np.array([r["winners1"] for r in hit])
    prize = np.array([r["prize1"] for r in hit])
    print(f"  periods with a tier-1 winner: {len(hit)}")
    print(f"  {'winner count':>16}{'n':>6}{'median prize':>16}{'mean prize':>16}")
    for low, high in ((1, 1), (2, 3), (4, 8), (9, 20), (21, 10**9)):
        mask = (winners >= low) & (winners <= high)
        if mask.sum() == 0:
            continue
        label = f"{low}" if low == high else f"{low}-{high if high < 10**8 else '+'}"
        print(f"  {label:>16}{int(mask.sum()):>6}{np.median(prize[mask]):>16,.0f}{np.mean(prize[mask]):>16,.0f}")
    corr = float(np.corrcoef(np.log(winners), np.log(prize))[0, 1])
    print(f"  corr(log winners, log prize) = {corr:+.3f}")

    out = ROOT / "reports" / "audit_ssq"
    out.mkdir(parents=True, exist_ok=True)
    (out / "randomness_and_crowding.json").write_text(
        json.dumps(
            {
                "periods": n,
                "red_chi2": round(chi_red, 4),
                "red_p": round(chi2_sf(chi_red, RED_MAX - 1), 6),
                "blue_chi2": round(chi_blue, 4),
                "blue_p": round(chi2_sf(chi_blue, BLUE_MAX - 1), 6),
                "overlap_mean": round(float(np.mean(overlaps)), 4),
                "overlap_z": round(float(z_ov), 4),
                "crowd2_median": round(float(np.median(crowd)), 4),
                "crowd2_p90": round(float(np.percentile(crowd, 90)), 4),
                "prize_winners_corr": round(corr, 4),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'randomness_and_crowding.json'}")


if __name__ == "__main__":
    main()
