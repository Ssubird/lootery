"""SSQ step 3: quantify the anti-popularity edge with a clean pari-mutuel test.

Tier 1 is contaminated for this purpose: its per-ticket prize is capped (500万 normally,
lifted during 派奖), so a lone winner can receive *less* than a shared one, and the
promotion periods also have higher sales. Tier 2 has no cap and always shares, so it is
the clean instrument: if per-ticket tier-2 prize falls as winner count rises, the
pari-mutuel mechanism is confirmed and avoiding crowded combinations is worth real money.

The edge is then expressed the only way it matters:

    uplift = (your expected co-winners) / (median player's expected co-winners)

If the crowd factor for birthday-heavy combinations is 1.30x the norm, a player who
avoids them faces ~1/1.30 of the average co-winner count, and therefore receives ~1.30x
the average per-ticket payout on every pari-mutuel tier.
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


def load() -> list[dict]:
    return json.loads(HIST.read_text(encoding="utf-8"))


def main() -> None:
    rows = load()
    usable = [r for r in rows if r["sales"] > 0 and r["tiers"][1]["count"] > 0 and r["tiers"][1]["prize"] > 0]
    print(f"{len(usable)} periods with a settled tier-2 payout")

    winners = np.array([r["tiers"][1]["count"] for r in usable], dtype=float)
    prize = np.array([r["tiers"][1]["prize"] for r in usable], dtype=float)
    total_paid = winners * prize

    print()
    print("=" * 92)
    print("1. Tier-2 is pari-mutuel: per-ticket prize vs winner count (no cap on this tier)")
    print("=" * 92)
    print(f"  {'winners':>14}{'n':>6}{'median prize':>16}{'total paid (median)':>22}")
    for low, high in ((1, 20), (21, 50), (51, 100), (101, 200), (201, 400), (401, 10**9)):
        mask = (winners >= low) & (winners <= high)
        if mask.sum() == 0:
            continue
        label = f"{low}" if low == high else f"{low}-{high if high < 10**8 else '+'}"
        print(f"  {label:>14}{int(mask.sum()):>6}{np.median(prize[mask]):>16,.0f}"
              f"{np.median(total_paid[mask]):>22,.0f}")
    corr = float(np.corrcoef(np.log(winners), np.log(prize))[0, 1])
    print(f"  corr(log winners, log prize) = {corr:+.4f}   (pari-mutuel predicts a strong negative)")
    # slope of log prize on log winners; -1.0 means perfect sharing with a fixed fund
    slope = float(np.polyfit(np.log(winners), np.log(prize), 1)[0])
    print(f"  slope d(log prize)/d(log winners) = {slope:+.4f}   (-1.0 = exactly fixed fund)")

    print()
    print("=" * 92)
    print("2. How much does a crowded combination cost? (crowd factor -> payout)")
    print("=" * 92)
    p_reds = 1.0 / RED_COMBOS
    p_blue_miss = (BLUE_MAX - 1) / BLUE_MAX
    crowd = []
    for row in usable:
        expected = (row["sales"] / 2.0) * p_reds * p_blue_miss
        crowd.append(row["tiers"][1]["count"] / expected if expected > 0 else float("nan"))
    crowd_arr = np.array(crowd)
    finite = np.isfinite(crowd_arr) & (crowd_arr > 0)
    crowd_arr = crowd_arr[finite]
    prize_arr = prize[finite]
    median_crowd = float(np.median(crowd_arr))
    print(f"  median crowd factor = {median_crowd:.4f} (1.00 would mean players pick uniformly)")

    buckets = np.percentile(crowd_arr, [0, 20, 40, 60, 80, 100])
    print(f"  {'crowd quintile':>16}{'n':>6}{'median crowd':>15}{'median prize':>16}{'vs median':>12}")
    reference = float(np.median(prize_arr))
    for index in range(5):
        lo, hi = buckets[index], buckets[index + 1]
        mask = (crowd_arr >= lo) & (crowd_arr <= hi)
        if mask.sum() == 0:
            continue
        med_prize = float(np.median(prize_arr[mask]))
        print(f"  {f'Q{index + 1}':>16}{int(mask.sum()):>6}{np.median(crowd_arr[mask]):>15.3f}"
              f"{med_prize:>16,.0f}{med_prize / reference:>12.3f}")

    print()
    print("=" * 92)
    print("3. The edge, stated as a number")
    print("=" * 92)
    # The two features with the largest measured crowd effect (from s02).
    birthday = np.array(
        [1.0 if all(r <= 31 for r in row["reds"]) else 0.0 for row in usable]
    )[finite]
    sums = np.array([sum(row["reds"]) for row in usable])[finite]
    low_sum = sums <= 102

    for label, mask, inverse in (
        ("all six reds <= 31 (birthday shape)", birthday == 1.0, birthday == 0.0),
        ("red sum <= 102 (low-sum shape)", low_sum, ~low_sum),
    ):
        crowded = float(np.median(crowd_arr[mask]))
        clean = float(np.median(crowd_arr[inverse]))
        print(f"  {label}")
        print(f"    crowded median {crowded:.3f} vs cleaner median {clean:.3f} "
              f"-> {(crowded / clean - 1) * 100:+.1f}% co-winners")
        print(f"    avoiding it multiplies pari-mutuel payout by {crowded / clean:.3f}x")

    both = (birthday == 1.0) & low_sum
    neither = (birthday == 0.0) & ~low_sum
    if both.sum() > 30 and neither.sum() > 30:
        ratio = float(np.median(crowd_arr[both]) / np.median(crowd_arr[neither]))
        print()
        print(f"  both crowded features together: {ratio:.3f}x co-winners vs neither")
        print(f"  -> a player who avoids both receives ~{ratio:.2f}x the per-ticket payout")
        print(f"     on every pari-mutuel tier, at identical odds.")

    print()
    print("  Important boundary: this raises the SHARE of a pari-mutuel prize, never the")
    print("  chance of winning. Fixed tiers (3..6) are untouched, and the draw itself is")
    print("  i.i.d. (s02: red p=0.059, blue p=0.894, overlap z=-0.52).")

    out = ROOT / "reports" / "audit_ssq"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pari_mutuel.json").write_text(
        json.dumps(
            {
                "periods": len(usable),
                "tier2_prize_winner_corr": round(corr, 4),
                "tier2_sharing_slope": round(slope, 4),
                "median_crowd": round(median_crowd, 4),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'pari_mutuel.json'}")


if __name__ == "__main__":
    main()
