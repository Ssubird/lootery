"""SSQ step 1: parse the 17500 text export into a structured history.

The file carries far more than the numbers. Each row also has sales, the jackpot pool,
and per-tier winner counts plus per-ticket prizes. Those columns are what make a real
strategy possible on 双色球, because the top two tiers are **pari-mutuel** (浮动奖, shared
among winners) -- so how crowded the winning combination was changes your payout, and
winner counts are an observable proxy for that crowding.

Column layout (31 fields, verified on 2003001 and 2026122):

    0      period
    1      date
    2..7   six reds, ascending
    8      blue
    9..14  six reds in draw order
    15     sales (yuan)
    16     jackpot pool (yuan)
    17/18  tier-1 winner count / prize per ticket
    19/20  tier-2 winner count / prize per ticket
    21/22  tier-3 count / prize
    23/24  tier-4 count / prize
    25/26  tier-5 count / prize
    27/28  tier-6 count / prize
    29,30  trailing fields (kept raw)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "ssq_asc.txt"
OUT = ROOT / "data" / "raw" / "ssq_history.json"

RED_MAX, RED_PICK = 33, 6
BLUE_MAX = 16


def parse() -> list[dict]:
    rows: list[dict] = []
    for line in SRC.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) != 31 or not fields[0].isdigit():
            continue
        reds = sorted(int(v) for v in fields[2:8])
        blue = int(fields[8])
        if len(set(reds)) != RED_PICK or not all(1 <= r <= RED_MAX for r in reds):
            raise ValueError(f"bad reds in {fields[0]}: {reds}")
        if not 1 <= blue <= BLUE_MAX:
            raise ValueError(f"bad blue in {fields[0]}: {blue}")
        rows.append(
            {
                "period": fields[0],
                "date": fields[1],
                "reds": reds,
                "blue": blue,
                "draw_order": [int(v) for v in fields[9:15]],
                "sales": int(fields[15]),
                "pool": int(fields[16]),
                "tiers": [
                    {"count": int(fields[17 + 2 * i]), "prize": int(fields[18 + 2 * i])}
                    for i in range(6)
                ],
                "tail": [fields[29], fields[30]],
            }
        )
    rows.sort(key=lambda row: int(row["period"]))
    return rows


def main() -> None:
    rows = parse()
    OUT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"parsed {len(rows)} periods: {rows[0]['period']} .. {rows[-1]['period']}")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")

    # sanity: totals per tier, and the pari-mutuel shape of tier 1
    print()
    print(f"  {'tier':>5}{'count median':>15}{'prize median':>15}{'prize min':>12}{'prize max':>14}")
    for index in range(6):
        counts = sorted(row["tiers"][index]["count"] for row in rows)
        prizes = sorted(row["tiers"][index]["prize"] for row in rows)
        print(f"  {index + 1:>5}{counts[len(counts) // 2]:>15,}{prizes[len(prizes) // 2]:>15,}"
              f"{prizes[0]:>12,}{prizes[-1]:>14,}")

    jackpots = [row["tiers"][0]["prize"] for row in rows]
    winners = [row["tiers"][0]["count"] for row in rows]
    print()
    print(f"  tier-1 per-winner prize: min {min(jackpots):,}  max {max(jackpots):,}  "
          f"mean {sum(jackpots) / len(jackpots):,.0f}")
    print(f"  tier-1 winner count    : 1 in {sum(1 for w in winners if w <= 1) / len(winners):.1%} "
          f"of periods, max {max(winners)}")

    # The whole anti-popularity thesis in one line: how much does the per-winner prize
    # vary because of crowding rather than because of the pool?
    import statistics

    pools = [row["pool"] for row in rows]
    print(f"  pool: median {statistics.median(pools):,.0f}, max {max(pools):,}")


if __name__ == "__main__":
    main()
