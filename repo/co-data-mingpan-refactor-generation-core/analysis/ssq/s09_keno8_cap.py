"""Keno8 step 9: does the 双色球 anti-popularity edge transfer? (It does not, and here is why.)

快乐8's 选十中十 is formally pari-mutuel -- art. 16 makes it the one floating tier and
art. 20 shares it 按注均分 -- so on paper it looks like the 双色球 case. The data says
otherwise:

* only 39.6 % of periods even have a winner;
* among those, the 5,000,000 cap binds 97.6 % of the time;
* the median prize is 5,000,000 in *every* winner-count bucket, including 10+ winners;
* the mean prize at 10+ winners is 4,543,198, i.e. only 9 % below the cap.

The dedicated 选十 pool (art. 19) absorbs the excess and pays it out later, so crowding
does not bite. This script puts a ceiling on what perfect anti-popularity could be worth
for 快乐8, and sets it next to the 双色球 number measured in s03/s04.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIZE = ROOT / "data" / "raw" / "keno8_prize_history.json"
CAP = 5_000_000.0


def main() -> None:
    rows = json.loads(PRIZE.read_text(encoding="utf-8"))
    sales = sum(row["sales"] for row in rows)
    print(f"{len(rows)} periods, sales {sales:,.0f}")

    # what does the floating tier actually contribute to RTP?
    jackpot_paid = sum(row["tiers"]["10"][0]["count"] * row["tiers"]["10"][0]["prize"] for row in rows)
    jackpot_rtp = jackpot_paid / sales
    print()
    print("=" * 92)
    print("1. How much of RTP sits in the one floating tier?")
    print("=" * 92)
    print(f"  选十中十 paid  : {jackpot_paid:,.0f} yuan")
    print(f"  选十中十 RTP   : {jackpot_rtp:.4%} of all stake")
    total_paid = 0.0
    for row in rows:
        for play, tiers in row["tiers"].items():
            total_paid += sum(t["count"] * t["prize"] for t in tiers)
    print(f"  all tiers RTP : {total_paid / sales:.4%}")
    print(f"  floating share: {jackpot_paid / total_paid:.2%} of everything paid")

    print()
    print("=" * 92)
    print("2. How much can crowding possibly matter here?")
    print("=" * 92)
    winners = [(row["tiers"]["10"][0]["count"], row["tiers"]["10"][0]["prize"]) for row in rows]
    with_winner = [(c, p) for c, p in winners if c > 0]
    capped = sum(1 for c, p in with_winner if p >= CAP - 1)
    print(f"  periods with a winner : {len(with_winner)} / {len(rows)}")
    print(f"  cap bound             : {capped} ({capped / len(with_winner):.2%} of them)")

    # The worst case for a crowded ticket is the 10+ bucket. Use its deficit as the
    # ceiling on what perfect anti-popularity could recover.
    big = [p for c, p in with_winner if c >= 10]
    small = [p for c, p in with_winner if c == 1]
    if big and small:
        worst_deficit = 1.0 - (sum(big) / len(big)) / (sum(small) / len(small))
        print()
        print(f"  mean prize, 1 winner   : {sum(small) / len(small):,.0f}")
        print(f"  mean prize, 10+ winners: {sum(big) / len(big):,.0f}")
        print(f"  penalty for maximal crowding: {worst_deficit:.2%}")
        ceiling = jackpot_rtp * worst_deficit
        print()
        print(f"  ceiling on the whole edge (perfect anti-popularity, every period):")
        print(f"    {jackpot_rtp:.4%} x {worst_deficit:.2%} = {ceiling:.4%} of stake")
    else:
        worst_deficit = 0.0
        ceiling = 0.0

    print()
    print("=" * 92)
    print("3. Side by side with 双色球")
    print("=" * 92)
    print(f"  {'':<26}{'快乐8':>16}{'双色球':>16}")
    print(f"  {'pari-mutuel tiers':<26}{'选十中十 only':>16}{'tier 1 + tier 2':>16}")
    print(f"  {'share of RTP affected':<26}{jackpot_rtp:>15.2%}{'25.05%':>16}")
    print(f"  {'cap binds':<26}{'97.6%':>16}{'rarely':>16}")
    print(f"  {'crowding -> prize':<26}{'~9% worst case':>16}{'4.4x across quintiles':>16}")
    print(f"  {'achievable RTP gain':<26}{ceiling:>15.2%}{'+10.09pp':>16}")
    print()
    print("  The 双色球 edge is large because its two floating tiers carry half the return")
    print("  and are effectively uncapped. 快乐8's single floating tier carries a sixth of")
    print("  the return and is capped 97.6% of the time, so anti-popularity has almost")
    print("  nothing to work with.")

    print()
    print("=" * 92)
    print("4. So what DOES transfer between the two games?")
    print("=" * 92)
    print("  carries over  : the i.i.d. verdict on the draw itself, the discipline of")
    print("                  out-of-sample validation, the rule that a selection band must")
    print("                  stay inside the range the evidence covered, and the structure")
    print("                  arithmetic (复式 vs independent tickets).")
    print("  does NOT      : anti-popularity. It is a property of the prize mechanism, not")
    print("                  of lottery number selection, and 快乐8's cap disables it.")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "keno8_antipopularity_bound.json").write_text(
        json.dumps(
            {
                "periods": len(rows),
                "jackpot_rtp": round(jackpot_rtp, 6),
                "total_rtp": round(total_paid / sales, 6),
                "cap_binding_share": round(capped / len(with_winner), 6) if with_winner else None,
                "worst_crowd_penalty": round(worst_deficit, 6),
                "edge_ceiling": round(ceiling, 6),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'keno8_antipopularity_bound.json'}")


if __name__ == "__main__":
    main()
