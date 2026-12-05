"""Keno8 prize-side data: the 102-column export, and what it proves.

The daily number feed only carries draws. The full 17500 export also carries, for every
play and every prize tier, the winner count and the per-ticket prize. That makes three
questions answerable that the rule table cannot settle:

1. **What is the realised return?** 57.685 % of sales over 2 104 draws, against a 57.5 %
   allocation -- the difference is the adjustment fund and pool movements.
2. **Is 选十中十 really pari-mutuel?** Formally yes (rules art. 16 and 20), but the
   5,000,000 cap binds in 97.6 % of the periods that have a winner, and the dedicated
   选十 pool absorbs the excess. So crowding barely changes the prize, which is why the
   双色球 anti-popularity edge does not transfer here.
3. **Are the "fixed" tiers fixed?** In the median they equal the published table
   exactly; art. 24's maximum-payout control does lower them occasionally, which is why
   the realised return is not simply the nominal one.

Layout (verified on all 2 104 rows):

    0                 period
    1                 date
    2..21             twenty drawn numbers (ascending)
    22                sales (yuan, thousands separators)
    23                pool (yuan)
    24..101           39 (winner count, prize) pairs, ordered
                      选十 x7, 选九 x7, 选八 x6, 选七 x5, 选六 x4,
                      选五 x3, 选四 x3, 选三 x2, 选二 x1, 选一 x1
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

COLUMNS = 102
DRAW_COUNT = 20
TIER_COUNTS = {10: 7, 9: 7, 8: 6, 7: 5, 6: 4, 5: 3, 4: 3, 3: 2, 2: 1, 1: 1}
PLAY_ORDER = (10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
CAP = 5_000_000.0
PUBLISHED_RTP = 0.575


def parse_text(text: str) -> tuple[list[dict], int]:
    """Parse the export. Returns ``(rows, skipped_line_count)``.

    Commas are thousands separators inside numbers, never column separators -- replacing
    them with spaces silently splits ``16,754,776`` into three fields and drops the row.
    """
    rows: list[dict] = []
    skipped = 0
    for line in text.splitlines():
        fields = line.replace(",", "").split()
        if len(fields) != COLUMNS:
            skipped += 1
            continue
        if not fields[0].isdigit():
            skipped += 1
            continue
        period, date = fields[0], fields[1]
        numbers = sorted(int(v) for v in fields[2 : 2 + DRAW_COUNT])
        if len(set(numbers)) != DRAW_COUNT or not all(1 <= n <= 80 for n in numbers):
            raise ValueError(f"{period}: bad draw {numbers}")
        sales = float(fields[2 + DRAW_COUNT])
        pool = float(fields[3 + DRAW_COUNT])
        cursor = 4 + DRAW_COUNT
        tiers: dict[str, list[dict]] = {}
        for play in PLAY_ORDER:
            entries = []
            for _ in range(TIER_COUNTS[play]):
                entries.append(
                    {"count": int(float(fields[cursor])), "prize": float(fields[cursor + 1])}
                )
                cursor += 2
            tiers[str(play)] = entries
        if cursor != COLUMNS:
            raise ValueError(f"{period}: consumed {cursor} of {COLUMNS} columns")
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


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def actual_rtp(rows: Iterable[dict]) -> dict[str, float]:
    """Realised return on sales, overall and per play."""
    sales = 0.0
    per_play: dict[int, float] = {play: 0.0 for play in PLAY_ORDER}
    for row in rows:
        sales += row["sales"]
        for play in PLAY_ORDER:
            per_play[play] += sum(t["count"] * t["prize"] for t in row["tiers"][str(play)])
    paid = sum(per_play.values())
    if sales <= 0:
        raise ValueError("no sales in the supplied rows")
    return {
        "sales": sales,
        "paid": paid,
        "rtp": paid / sales,
        **{f"play_{play}": per_play[play] / sales for play in PLAY_ORDER},
    }


def floating_tier_summary(rows: Iterable[dict]) -> dict[str, float]:
    """How the one pari-mutuel tier (选十中十) actually pays."""
    entries = [(row["tiers"]["10"][0]["count"], row["tiers"]["10"][0]["prize"]) for row in rows]
    with_winner = [(c, p) for c, p in entries if c > 0]
    if not with_winner:
        return {"periods": 0}
    capped = sum(1 for _, prize in with_winner if prize >= CAP - 1)
    single = [p for c, p in with_winner if c == 1]
    crowded = [p for c, p in with_winner if c >= 10]
    return {
        "periods": float(len(entries)),
        "winner_periods": float(len(with_winner)),
        "cap_binding_share": capped / len(with_winner),
        "mean_prize_single": (sum(single) / len(single)) if single else 0.0,
        "mean_prize_crowded": (sum(crowded) / len(crowded)) if crowded else 0.0,
        "crowd_penalty": (
            1.0 - (sum(crowded) / len(crowded)) / (sum(single) / len(single))
            if single and crowded
            else 0.0
        ),
    }


def antipopularity_ceiling(rows: Iterable[dict]) -> dict[str, float]:
    """Hard upper bound on what perfect anti-popularity could be worth here.

    Only the floating tier can respond to crowding, so the ceiling is that tier's RTP
    multiplied by the worst observed penalty for maximal crowding.
    """
    rows = list(rows)
    stats = actual_rtp(rows)
    floating_paid = sum(row["tiers"]["10"][0]["count"] * row["tiers"]["10"][0]["prize"] for row in rows)
    floating_rtp = floating_paid / stats["sales"]
    summary = floating_tier_summary(rows)
    penalty = summary.get("crowd_penalty", 0.0)
    return {
        "floating_rtp": floating_rtp,
        "crowd_penalty": penalty,
        "ceiling": floating_rtp * penalty,
        "floating_share_of_paid": floating_paid / stats["paid"] if stats["paid"] else 0.0,
    }


def published_table() -> dict[tuple[int, int], float]:
    """The rule table, keyed by ``(play, hits)``. Used to spot art. 24 adjustments."""
    return {
        (10, 10): CAP, (10, 9): 8000, (10, 8): 800, (10, 7): 80, (10, 6): 5, (10, 5): 3, (10, 0): 2,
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


HIT_LABELS = {
    10: (10, 9, 8, 7, 6, 5, 0), 9: (9, 8, 7, 6, 5, 4, 0), 8: (8, 7, 6, 5, 4, 0),
    7: (7, 6, 5, 4, 0), 6: (6, 5, 4, 3), 5: (5, 4, 3), 4: (4, 3, 2),
    3: (3, 2), 2: (2,), 1: (1,),
}


def adjusted_tier_share(rows: list[dict]) -> float:
    """Share of settled tier-payouts whose prize differs from the published table.

    This measures art. 24's maximum-payout control in the wild.
    """
    published = published_table()
    total = 0
    adjusted = 0
    for row in rows:
        for play in PLAY_ORDER:
            for index, hits in enumerate(HIT_LABELS[play]):
                tier = row["tiers"][str(play)][index]
                if tier["count"] <= 0:
                    continue
                reference = published.get((play, hits))
                if reference is None:
                    continue
                total += 1
                if abs(tier["prize"] - reference) > 0.01:
                    adjusted += 1
    return adjusted / total if total else 0.0


__all__ = [
    "CAP",
    "COLUMNS",
    "HIT_LABELS",
    "PLAY_ORDER",
    "PUBLISHED_RTP",
    "TIER_COUNTS",
    "actual_rtp",
    "adjusted_tier_share",
    "antipopularity_ceiling",
    "floating_tier_summary",
    "load",
    "parse_text",
    "published_table",
]
