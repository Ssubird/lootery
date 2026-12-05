"""K6: 快乐8 限额赔付 (max-payout control) in the data — the one place where the numbers
you pick can change a fixed prize.  Rule: 风险控制方案 §二 — when a play owes more than the
draw's maximum payout, every tier of that play is paid proportionally less.
"""
from __future__ import annotations

import sys

import numpy as np

from common import KL8_TIERS, hyper_pmf, load_kl8

sys.stdout.reconfigure(encoding="utf-8")
rows = [r for r in load_kl8() if r["tiers"]]
STD_OLD = {(5, 5): 1000, (5, 4): 21, (5, 3): 3, (4, 4): 100, (3, 3): 53, (7, 7): 10000}
print("== draws whose 选五/选七 prizes were cut (not promotions) ==")
for r in rows:
    p55, p54 = r["tiers"][(5, 5)][1], r["tiers"][(5, 4)][1]
    if 0 < p55 < 1000 or (0 < p54 < 20):
        ratio = {k: r["tiers"][k][1] for k in ((5, 5), (5, 4), (5, 3), (7, 7), (7, 6), (4, 4), (3, 3))}
        exp55 = None
        print(f"  {r['period']} {r['date']} sales {r['sales'] / 1e6:.1f}M  numbers {' '.join(f'{n:02d}' for n in r['numbers'])}")
        print(f"     prizes paid: {ratio}")
        for play in (3, 4, 5, 7):
            hits = dict(KL8_TIERS)[play]
            pmf = hyper_pmf(play)
            paid = sum(r["tiers"][(play, h)][0] * r["tiers"][(play, h)][1] for h in hits)
            top = hits[0]
            print(f"     选{play}: 中{top} {int(r['tiers'][(play, top)][0]):,} 注")

print("\n== how 'crowded' the drawn numbers were: 选五中五 winners / (选五 tickets x P(5/5)) ==")
pmf5 = hyper_pmf(5)
crowd = []
for r in rows:
    w5, w4, w3 = (r["tiers"][(5, h)][0] for h in (5, 4, 3))
    tickets = w3 / pmf5[3] if w3 else 0                      # 选五 tickets, estimated from the 中3 tier
    if tickets > 0:
        crowd.append((w5 / (tickets * pmf5[5]), r["period"]))
c = np.array([v for v, _ in crowd])
print(f"  draws {len(c)}: median {np.median(c):.2f}, p90 {np.quantile(c, .9):.2f}, p99 {np.quantile(c, .99):.2f}, max {c.max():.2f} ({max(crowd)[1]})")
print(f"  draws with the crowd above 3x: {(c > 3).sum()}  ({(c > 3).mean():.2%});  cut events: 2 in {len(rows)} draws ({2 / len(rows):.3%})")
