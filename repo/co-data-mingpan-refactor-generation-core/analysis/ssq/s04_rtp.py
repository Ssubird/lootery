"""SSQ step 4: exact RTP decomposition, and what anti-popularity is actually worth.

RTP per tier needs no probability model: each ticket costs 2 yuan, so

    RTP_tier = sum(tier winners x tier prize) / sum(sales)

That is the empirical return rate, measured directly from 3 400+ draws.

Two things follow:

* how much of the return sits in the pari-mutuel tiers (1 and 2), which is the only part
  anti-popularity can move;
* the resulting RTP for a player whose combinations attract 1/1.40 of the average
  co-winners (the measured advantage from avoiding birthday-shaped and low-sum reds).

The answer is expected to remain negative -- SSQ returns about half of stake and a 1.4x
multiplier on part of it does not close a 2x gap. The point is that it is a *real*
improvement in expectation, which no Keno8 strategy can offer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "data" / "raw" / "ssq_history.json"
TIER_NAMES = ("一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖")
# Measured in s03: avoiding both crowded shapes divides co-winners by this factor.
ANTI_POPULARITY_UPLIFT = 1.403


def load() -> list[dict]:
    return json.loads(HIST.read_text(encoding="utf-8"))


def main() -> None:
    rows = [r for r in load() if r["sales"] > 0]
    sales = sum(r["sales"] for r in rows)
    print(f"{len(rows)} periods, total sales {sales:,} yuan ({(len(rows))} draws)")

    paid = []
    for index in range(6):
        total = sum(r["tiers"][index]["count"] * r["tiers"][index]["prize"] for r in rows)
        paid.append(total)

    print()
    print("=" * 92)
    print("1. RTP decomposition, measured directly from the data")
    print("=" * 92)
    print(f"  {'tier':<8}{'total paid':>20}{'share of payout':>18}{'RTP':>10}{'pari-mutuel':>14}")
    grand = sum(paid)
    for index, name in enumerate(TIER_NAMES):
        rtp = paid[index] / sales
        pari = "yes" if index < 2 else "no"
        print(f"  {name:<8}{paid[index]:>20,}{paid[index] / grand:>17.2%}{rtp:>10.2%}{pari:>14}")
    overall = grand / sales
    print(f"  {'合计':<8}{grand:>20,}{1.0:>17.2%}{overall:>10.2%}")

    pari_rtp = (paid[0] + paid[1]) / sales
    fixed_rtp = overall - pari_rtp
    print()
    print(f"  pari-mutuel share of RTP : {pari_rtp:.2%}  ({pari_rtp / overall:.1%} of all return)")
    print(f"  fixed-tier share of RTP  : {fixed_rtp:.2%}")

    print()
    print("=" * 92)
    print("2. What anti-popularity is worth")
    print("=" * 92)
    print(f"  measured co-winner advantage : {ANTI_POPULARITY_UPLIFT:.3f}x fewer co-winners")
    print(f"  applies to                    : tiers 1-2 only (pari-mutuel)")
    uplifted = pari_rtp * ANTI_POPULARITY_UPLIFT + fixed_rtp
    print()
    print(f"  RTP, average player           : {overall:.2%}")
    print(f"  RTP, anti-popular player      : {uplifted:.2%}")
    print(f"  gain                          : {uplifted - overall:+.2%} of stake "
          f"({(uplifted / overall - 1) * 100:+.1f}% relative)")
    print()
    if uplifted < 1.0:
        print(f"  Still a losing game by {1 - uplifted:.2%} per yuan staked. The improvement is")
        print("  real and free, but it does not make SSQ profitable -- nothing does.")
    else:
        print("  Positive! Investigate further.")

    print()
    print("=" * 92)
    print("3. What the numbers mean per ticket")
    print("=" * 92)
    stake = 2.0
    print(f"  {'player':<24}{'expected return per 2-yuan ticket':>36}")
    print(f"  {'average':<24}{stake * overall:>34.4f} 元")
    print(f"  {'anti-popular':<24}{stake * uplifted:>34.4f} 元")
    print(f"  {'difference':<24}{stake * (uplifted - overall):>34.4f} 元  "
          f"({(uplifted - overall) / overall * 100:+.1f}% of the loss recovered)")

    out = ROOT / "reports" / "audit_ssq"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rtp.json").write_text(
        json.dumps(
            {
                "periods": len(rows),
                "total_sales": sales,
                "rtp_overall": round(overall, 6),
                "rtp_pari_mutuel": round(pari_rtp, 6),
                "rtp_fixed": round(fixed_rtp, 6),
                "anti_popularity_uplift": ANTI_POPULARITY_UPLIFT,
                "rtp_anti_popular": round(uplifted, 6),
                "tier_rtp": {
                    TIER_NAMES[i]: round(paid[i] / sales, 6) for i in range(6)
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'rtp.json'}")


if __name__ == "__main__":
    main()
