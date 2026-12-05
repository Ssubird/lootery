"""Keno8 step 8: parse the full prize data and re-examine the fixed-odds premise.

The 17500 export carries 102 columns: the 20 drawn numbers, sales, the pool, then every
prize tier for every play as (winner count, per-ticket prize).

Two things it settles that the rule table alone could not:

1. **选十中十 is NOT fixed odds.** Official rule art. 16 makes it the one floating tier,
   art. 20 shares it 按注均分 with a 5,000,000 cap, and art. 19 rolls the uncapped excess
   into a dedicated pool. That means the anti-popularity effect measured for 双色球
   applies here too, at least to this one tier.

2. **Even the "fixed" tiers are adjusted.** Art. 24 imposes a maximum total payout, and
   the observed per-ticket prizes are systematically below the published table
   (选六中六 2880 vs 3000, 选四中四 93 vs 100, 选一中一 4.5 vs 4.6). So the nominal
   57.5 % is an upper bound on what is actually paid.

Note the 选一 tier in the data pays 4.5 even though the rule says 4.6 -- the adjustment is
real, not a parsing error, and it is applied per period.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "kl8_asc.txt"
OUT = ROOT / "data" / "raw" / "keno8_prize_history.json"

# tiers per play, in the order the file uses (descending hits, then the "no hit" tier)
TIER_COUNTS = {10: 7, 9: 7, 8: 6, 7: 5, 6: 4, 5: 3, 4: 3, 3: 2, 2: 1, 1: 1}
PLAY_ORDER = (10, 9, 8, 7, 6, 5, 4, 3, 2, 1)


def parse() -> tuple[list[dict], int]:
    rows: list[dict] = []
    skipped = 0
    for line in SRC.read_text(encoding="utf-8", errors="replace").splitlines():
        # commas are thousands separators inside numbers, not column separators
        fields = line.replace(",", "").split()
        if len(fields) != 102:
            skipped += 1
            continue
        period, date = fields[0], fields[1]
        numbers = sorted(int(v) for v in fields[2:22])
        sales = float(fields[22])
        pool = float(fields[23])
        cursor = 24
        tiers: dict[str, list[dict]] = {}
        for play in PLAY_ORDER:
            count = TIER_COUNTS[play]
            entries = []
            for _ in range(count):
                entries.append({"count": int(float(fields[cursor])), "prize": float(fields[cursor + 1])})
                cursor += 2
            tiers[str(play)] = entries
        if cursor != 102:
            raise ValueError(f"{period}: consumed {cursor} of 102 columns")
        rows.append(
            {
                "period": period,
                "date": date,
                "numbers": numbers,
                "sales": sales,
                "pool": pool,
                "tiers": tiers,
            }
        )
    rows.sort(key=lambda row: int(row["period"]))
    return rows, skipped


def main() -> None:
    rows, skipped = parse()
    OUT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"parsed {len(rows)} periods: {rows[0]['period']} .. {rows[-1]['period']} ({skipped} lines skipped)")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024 / 1024:.1f} MB)")

    sales = sum(row["sales"] for row in rows)
    paid = 0.0
    per_play: dict[int, float] = {play: 0.0 for play in PLAY_ORDER}
    for row in rows:
        for play in PLAY_ORDER:
            total = sum(tier["count"] * tier["prize"] for tier in row["tiers"][str(play)])
            per_play[play] += total
            paid += total

    print()
    print("=" * 92)
    print("1. Actual return on sales, measured from every settled draw")
    print("=" * 92)
    print(f"  total sales : {sales:,.0f} yuan")
    print(f"  total paid  : {paid:,.0f} yuan")
    print(f"  actual RTP  : {paid / sales:.4%}   (the rule allocation is 57.5%)")
    print()
    print(f"  {'play':>6}{'total paid':>22}{'share':>10}")

    for play in PLAY_ORDER:
        print(f"  选{play:<4}{per_play[play]:>22,.0f}{per_play[play] / paid:>10.2%}")

    print()
    print("=" * 92)
    print("2. Did the published fixed prizes actually get paid?")
    print("=" * 92)
    published = {
        (10, 9): 8000, (10, 8): 800, (10, 7): 80, (10, 6): 5, (10, 5): 3, (10, 0): 2,
        (9, 9): 300000, (9, 8): 2000, (9, 7): 200, (9, 6): 20, (9, 5): 5, (9, 4): 3, (9, 0): 2,
        (8, 8): 50000, (8, 7): 800, (8, 6): 88, (8, 5): 10, (8, 4): 3, (8, 0): 2,
        (7, 7): 10000, (7, 6): 288, (7, 5): 28, (7, 4): 4, (7, 0): 2,
        (6, 6): 3000, (6, 5): 30, (6, 4): 10, (6, 3): 3,
        (5, 5): 1000, (5, 4): 21, (5, 3): 3,
        (4, 4): 100, (4, 3): 5, (4, 2): 3,
        (3, 3): 53, (3, 2): 3,
        (2, 2): 19,
        (1, 1): 4.6,
    }
    print(f"  {'tier':>12}{'published':>12}{'observed median':>18}{'ratio':>9}")
    observed: dict[tuple[int, int], float] = {}
    labels = {
        10: [10, 9, 8, 7, 6, 5, 0], 9: [9, 8, 7, 6, 5, 4, 0], 8: [8, 7, 6, 5, 4, 0],
        7: [7, 6, 5, 4, 0], 6: [6, 5, 4, 3], 5: [5, 4, 3], 4: [4, 3, 2],
        3: [3, 2], 2: [2], 1: [1],
    }
    for play in PLAY_ORDER:
        for index, hits in enumerate(labels[play]):
            values = sorted(row["tiers"][str(play)][index]["prize"] for row in rows if row["tiers"][str(play)][index]["count"] > 0)
            if not values:
                continue
            median = values[len(values) // 2]
            observed[(play, hits)] = median
            reference = published.get((play, hits))
            if reference is None:
                continue
            flag = "" if abs(median - reference) < 0.01 else "  <- adjusted"
            print(f"  {'选' + str(play) + '中' + str(hits):>12}{reference:>12,.1f}{median:>18,.1f}"
                  f"{median / reference:>9.3f}{flag}")

    print()
    print("=" * 92)
    print("3. 选十中十: the one floating tier")
    print("=" * 92)
    jackpot = [(row["tiers"]["10"][0]["count"], row["tiers"]["10"][0]["prize"], row["period"]) for row in rows]
    hits = [(count, prize, period) for count, prize, period in jackpot if count > 0]
    print(f"  periods with at least one 中十 winner: {len(hits)} / {len(rows)} "
          f"({len(hits) / len(rows):.1%})")
    print(f"  winner counts: min {min(c for c, _, _ in hits)}, max {max(c for c, _, _ in hits)}, "
          f"median {sorted(c for c, _, _ in hits)[len(hits) // 2]}")
    capped = sum(1 for count, prize, _ in hits if prize >= 4_999_999)
    print(f"  periods where the 500万 cap bound: {capped} ({capped / len(hits):.1%} of winner periods)")
    print()
    print(f"  {'winner count':>14}{'n':>6}{'median prize':>16}{'mean prize':>16}")
    for low, high in ((1, 1), (2, 2), (3, 4), (5, 9), (10, 10**9)):
        group = [prize for count, prize, _ in hits if low <= count <= high]
        if not group:
            continue
        label = f"{low}" if low == high else f"{low}-{high if high < 10**8 else '+'}"
        group.sort()
        print(f"  {label:>14}{len(group):>6}{group[len(group) // 2]:>16,.0f}{sum(group) / len(group):>16,.0f}")

    out = ROOT / "reports" / "audit_20261025"
    out.mkdir(parents=True, exist_ok=True)
    (out / "keno8_prize_reality.json").write_text(
        json.dumps(
            {
                "periods": len(rows),
                "sales": sales,
                "paid": paid,
                "actual_rtp": round(paid / sales, 6),
                "per_play_paid": {str(k): round(v, 2) for k, v in per_play.items()},
                "jackpot_periods": len(hits),
                "jackpot_capped_periods": capped,
                "observed_prizes": {f"{k[0]}_{k[1]}": v for k, v in observed.items()},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n  wrote {out / 'keno8_prize_reality.json'}")


if __name__ == "__main__":
    main()
