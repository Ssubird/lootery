"""双色球 history: parse the 17500 export and persist it.

Separate from :mod:`ssq_plan` because parsing and planning fail for different reasons and
are refreshed on different schedules. The export is the 31-column text file described in
``数据接口地址.md``; the columns beyond the numbers carry sales, the jackpot pool, and the
winner count plus per-ticket prize for each of the six tiers, which is what makes the
anti-popularity model fittable at all.
"""

from __future__ import annotations

import json
from pathlib import Path

RED_MAX, RED_PICK, BLUE_MAX = 33, 6, 16
COLUMNS = 31
TIER_COUNT = 6


def parse_export(text: str) -> tuple[list[dict], int]:
    """Parse the export text. Returns ``(rows, skipped_line_count)``."""
    rows: list[dict] = []
    skipped = 0
    for line in text.splitlines():
        fields = line.replace(",", "").split()
        if len(fields) != COLUMNS or not fields[0].isdigit():
            skipped += 1
            continue
        reds = sorted(int(v) for v in fields[2:8])
        blue = int(fields[8])
        if len(set(reds)) != RED_PICK or not all(1 <= r <= RED_MAX for r in reds):
            raise ValueError(f"{fields[0]}: bad reds {reds}")
        if not 1 <= blue <= BLUE_MAX:
            raise ValueError(f"{fields[0]}: bad blue {blue}")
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
                    for i in range(TIER_COUNT)
                ],
            }
        )
    rows.sort(key=lambda row: int(row["period"]))
    return rows, skipped


def save(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def latest(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("no rows")
    return max(rows, key=lambda row: int(row["period"]))


def coverage(rows: list[dict]) -> dict[str, object]:
    """A compact description of what the loaded history covers."""
    if not rows:
        return {"rows": 0}
    ordered = sorted(rows, key=lambda row: int(row["period"]))
    return {
        "rows": len(ordered),
        "first_period": ordered[0]["period"],
        "first_date": ordered[0]["date"],
        "last_period": ordered[-1]["period"],
        "last_date": ordered[-1]["date"],
        "settled_with_prizes": sum(1 for row in ordered if row["tiers"][1]["count"] > 0),
    }


__all__ = [
    "BLUE_MAX",
    "COLUMNS",
    "RED_MAX",
    "RED_PICK",
    "coverage",
    "latest",
    "load",
    "parse_export",
    "save",
]
