"""K5: KL8 promotion windows (the only stages in which expected value changes).

Sources: prize columns in the history file (2021-2023 promos changed the base prize),
official 2026 announcement (bonus paid on top, ticket >= 20 yuan), and the sales series
(to find windows whose bonus is not visible in the prize columns).
"""
from __future__ import annotations

import datetime as dt
from math import comb

import numpy as np

from common import load_kl8

rows = load_kl8()
for r in rows:
    r["d"] = dt.date.fromisoformat(r["date"])
sales = np.array([r["sales"] for r in rows])

print("== sales-jump windows: sales / median(sales 8..35 days earlier) >= 1.15 for >= 7 draws ==")
ratio = np.ones(len(rows))
for i in range(40, len(rows)):
    ratio[i] = sales[i] / np.median(sales[i - 35:i - 7])
i = 40
wins = []
while i < len(rows):
    if ratio[i] >= 1.15:
        j = i
        miss = 0
        while j + 1 < len(rows) and miss <= 2:
            j += 1
            miss = miss + 1 if ratio[j] < 1.10 else 0
        j -= miss
        if j - i + 1 >= 7:
            wins.append((i, j))
        i = j + 1
    else:
        i += 1
for a, b in wins:
    print(f"  {rows[a]['period']} {rows[a]['date']} .. {rows[b]['period']} {rows[b]['date']}  draws {b - a + 1:>3}  "
          f"sales x{np.median(ratio[a:b + 1]):.2f}  (median {np.median(sales[a:b + 1]) / 1e6:.0f}M)")

BASE = {1: {1: 4.5}, 2: {2: 19}, 3: {3: 52, 2: 3}, 4: {4: 93, 3: 5, 2: 3}, 5: {5: 1000, 4: 20, 3: 3}, 6: {6: 2880, 5: 30, 4: 10, 3: 3}}


def rtp(tb):
    return {k: sum(comb(20, h) * comb(60, k - h) / comb(80, k) * v for h, v in t.items()) / 2 for k, t in tb.items()}


def bump(**kw):
    tb = {k: dict(v) for k, v in BASE.items()}
    for key, val in kw.items():
        k, h = int(key[1]), int(key[3])
        tb[k][h] = val
    return tb


now = rtp(BASE)
print("\n== RTP by play: base table vs each promotion (qualifying tickets) ==")
print(f"  {'':<44}" + "".join(f"{'选' + str(k):>8}" for k in range(1, 7)))
print(f"  {'base (2025-12-30 table)':<44}" + "".join(f"{now[k]:>8.2%}" for k in range(1, 7)))
promos = [
    ("2021-06-16~07-17 32期 (base prize raised)", bump(x1z1=5, x2z2=21, x3z3=60, x4z4=140, x5z5=1300, x6z6=4000)),
    ("2022-05-20~07-01 43期 (base prize raised)", bump(x1z1=5, x2z2=23, x5z5=1400, x6z6=5000)),
    ("2023-06-08~06-26 19期 (base prize raised)", bump(x2z2=23, x3z3=70, x5z5=1400, x6z6=5000)),
    ("2026-08-28~10-05 35期 票>=20元 封顶", bump(x2z2=25, x5z5=1400, x6z6=5000)),
    ("2026-08-28~10-05 35期 票>=20元 保底", bump(x2z2=23, x5z5=1300, x6z6=4500)),
]
for lab, tb in promos:
    r = rtp(tb)
    print(f"  {lab:<44}" + "".join(f"{r[k]:>8.2%}" + ("" if abs(r[k] - now[k]) < 0.004 else "") for k in range(1, 7)))

days = {2021: 32, 2022: 43, 2023: 19, 2026: 35}
print("\n== how much of each year was a promotion ==")
for y in range(2021, 2027):
    n = sum(1 for r in rows if r["period"][:4] == str(y))
    print(f"  {y}: draws {n:>3}, promo draws {days.get(y, 0):>3} ({days.get(y, 0) / n:.0%})")

print("\n== what the crowd did during the 2026 promo (official notice 2026250) ==")
print("  选五中五 8955 注，其中拿到奖上奖 7184 注 (80.2%)；选二中二 1,569,593 注，奖上奖 1,546,630 注 (98.5%)")
print("  -> 5 张选五里有 1 张因为单票不足 20 元，白白错过 +400 元/注")

print("\n== value of the 2026 promo to a 选5 player, per 1000 yuan staked ==")
for lab, bonus in (("封顶 +400", 400), ("保底 +300", 300)):
    add = bonus * comb(20, 5) / comb(80, 5) / 2
    print(f"  {lab}: RTP {now[5]:.2%} -> {now[5] + add:.2%}   期望多拿回 {add * 1000:.0f} 元 / 千元   亏损率从 {1 - now[5]:.1%} 降到 {1 - now[5] - add:.1%}")
