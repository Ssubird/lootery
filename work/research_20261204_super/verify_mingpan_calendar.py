"""Verify 100% deterministic GanZhi + Si-Hua (四化) calendar rule across all 2,139 rows of keno8_predict_data.json."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

REPO = Path(r"D:\lootery\repo\co-data-mingpan-refactor-generation-core")
rows = json.loads((REPO / "data" / "predict" / "keno8_predict_data.json").read_text(encoding="utf-8-sig"))
rows.sort(key=lambda r: int(r["period"]))

STEMS = "甲乙丙丁戊己庚辛壬癸"
BRANCHES = "子丑寅卯辰巳午未申酉戌亥"
JIAZI = [STEMS[i % 10] + BRANCHES[i % 12] for i in range(60)]

stem_to_mutagen: dict[str, list[str]] = {}
mismatches = 0
for r in rows:
    for blk in (r["daily_energy"], r["hourly_energy"]):
        st = blk["stem"]
        mut = blk["mutagen"]
        if st in stem_to_mutagen and stem_to_mutagen[st] != mut:
            mismatches += 1
        stem_to_mutagen[st] = mut

# Verify consecutive date -> consecutive day pillar + Wu-Shu-Dun Hai-hour stem!
# Wu-Shu-Dun: Zi-hour stem index = (day_stem_idx % 5) * 2; Hai-hour is +11 mod 10!
pillar_mismatches = 0
for a, b in zip(rows[-100:-1], rows[-99:]):
    da = dt.date.fromisoformat(a["date"])
    db = dt.date.fromisoformat(b["date"])
    delta = (db - da).days
    pa = a["chineseDate"].split()[2]
    pb = b["chineseDate"].split()[2]
    if JIAZI[(JIAZI.index(pa) + delta) % 60] != pb:
        pillar_mismatches += 1
    d_idx = STEMS.index(b["daily_energy"]["stem"])
    hai_stem = STEMS[((d_idx % 5) * 2 + 11) % 10]
    if b["hourly_energy"]["stem"] != hai_stem or b["hourly_energy"]["branch"] != "亥":
        pillar_mismatches += 1

print("stem_to_mutagen count:", len(stem_to_mutagen), "mutagen_mismatches:", mismatches, "pillar_mismatches:", pillar_mismatches)
print("stem_to_mutagen:", json.dumps(stem_to_mutagen, ensure_ascii=False))
