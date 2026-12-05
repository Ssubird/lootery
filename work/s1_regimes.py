"""S1: SSQ regimes read straight from the published prize data.

What the file can tell us without trusting anyone's memory of the rules:
  * the share of sales that funds the floating tiers (from tier-2 arithmetic)
  * the tier-1 formula and any cap on it
  * what the two trailing columns are, and when they were non-zero
  * promotion (派奖) windows, from anomalies in the fixed tiers
"""
from __future__ import annotations

import numpy as np

from common import load_ssq

rows = load_ssq()
print(f"{len(rows)} periods {rows[0]['period']}..{rows[-1]['period']} ({rows[-1]['date']})")

# ---- trailing columns
print("\n== trailing two columns: distinct patterns by year ==")
by_year = {}
for r in rows:
    y = r["period"][:4]
    a, b = r["tail"]
    key = ("nonzero" if float(a.replace(',', '')) > 0 else "zero", b)
    by_year.setdefault(y, {}).setdefault(key, []).append(r["period"])
for y in sorted(by_year)[-6:]:
    for key, ps in by_year[y].items():
        print(f"  {y} {key}: n={len(ps)} {ps[0]}..{ps[-1]}")

act = [r for r in rows if float(r["tail"][0].replace(',', '')) > 0]
if act:
    print(f"\n  tail active periods: {len(act)}  first {act[0]['period']} {act[0]['date']}  last {act[-1]['period']} {act[-1]['date']}")
    p30 = 20 * 2925 / 1107568 * 15 / 16
    ratio = [float(r["tail"][0].replace(',', '')) / (r["sales"] / 2) for r in act]
    print(f"  tail count / tickets: median {np.median(ratio):.4%}  (P(3 red + 0 blue) = {p30:.4%})")
    print("  pool just before first active / at last active:")
    i0 = rows.index(act[0])
    for j in range(max(0, i0 - 3), i0 + 2):
        print(f"    {rows[j]['period']} pool {rows[j]['pool']:>16,.0f} tail {rows[j]['tail']}")
    i1 = rows.index(act[-1])
    for j in range(i1 - 2, min(len(rows), i1 + 3)):
        print(f"    {rows[j]['period']} pool {rows[j]['pool']:>16,.0f} tail {rows[j]['tail']}")

# ---- prize fund share: tier2 fund = 25% * (share*sales - fixed payouts)
print("\n== implied high-tier fund share of sales (last 400 with tier-2 winners) ==")
shares = []
for r in rows[-400:]:
    n2, p2 = r["tiers"][1]
    if n2 <= 0 or r["sales"] <= 0:
        continue
    fixed = sum(r["tiers"][i][0] * r["tiers"][i][1] for i in range(2, 6))
    fixed += float(r["tail"][0].replace(',', '')) * float(r["tail"][1])
    high = 4 * n2 * p2
    shares.append((high + fixed) / r["sales"])
shares = np.array(shares)
print(f"  (4*N2*P2 + fixed incl. tail)/sales: median {np.median(shares):.4f}  p10 {np.quantile(shares, .1):.4f}  p90 {np.quantile(shares, .9):.4f}")
shares2 = []
for r in rows[-400:]:
    n2, p2 = r["tiers"][1]
    if n2 <= 0 or r["sales"] <= 0:
        continue
    fixed = sum(r["tiers"][i][0] * r["tiers"][i][1] for i in range(2, 6))
    shares2.append((4 * n2 * p2 + fixed) / r["sales"])
print(f"  same, excluding tail payouts     : median {np.median(shares2):.4f}")

# ---- tier-1 formula check
print("\n== tier-1: actual vs 5M + 0.20*H/N1 (H from tier 2), last 60 periods with winners ==")
print(f"  {'period':>8}{'sales(M)':>10}{'pool(M)':>10}{'N1':>4}{'P1':>12}{'pred':>12}{'N1*P1(M)':>10}{'N2':>5}{'P2':>9}{'tail':>12}")
k = 0
for idx in range(len(rows) - 1, 0, -1):
    r = rows[idx]
    n1, p1 = r["tiers"][0]
    n2, p2 = r["tiers"][1]
    if n1 <= 0 or n2 <= 0:
        continue
    high = 4 * n2 * p2
    pred = min(5e6, (0.55 * high + rows[idx - 1]["pool"]) / n1) + min(5e6, 0.20 * high / n1)
    print(f"  {r['period']:>8}{r['sales'] / 1e6:>10.1f}{r['pool'] / 1e6:>10.1f}{int(n1):>4}{p1:>12,.0f}{pred:>12,.0f}{n1 * p1 / 1e6:>10.2f}{int(n2):>5}{p2:>9,.0f}{r['tail'][0]:>12}")
    k += 1
    if k >= 45:
        break

print("\n== largest tier-1 totals since 2024 ==")
big = sorted((r for r in rows if r["period"] >= "2024001"), key=lambda r: -r["tiers"][0][0] * r["tiers"][0][1])[:14]
for r in big:
    n1, p1 = r["tiers"][0]
    print(f"  {r['period']} {r['date']} N1={int(n1):>3} P1={p1:>12,.0f} total={n1 * p1 / 1e6:>8.2f}M sales={r['sales'] / 1e6:.0f}M")

# ---- fixed tier anomalies = promotions
print("\n== fixed-tier prize anomalies (promotion windows) ==")
std = {2: 3000, 3: 200, 4: 10, 5: 5}
odd = [r for r in rows if any(r["tiers"][i][1] not in (std[i], 0) for i in std)]
print(f"  periods with non-standard fixed prizes: {len(odd)}")
for r in odd[-12:]:
    print("   ", r["period"], r["date"], [r["tiers"][i][1] for i in range(6)])

# ---- sales & pool by year, and recent trajectory
print("\n== sales / pool by year (median) ==")
for y in sorted({r["period"][:4] for r in rows})[-8:]:
    g = [r for r in rows if r["period"][:4] == y]
    print(f"  {y} n={len(g):>3} sales {np.median([r['sales'] for r in g]) / 1e6:>7.1f}M  pool median {np.median([r['pool'] for r in g]) / 1e6:>8.1f}M  max {max(r['pool'] for r in g) / 1e6:>8.1f}M  min {min(r['pool'] for r in g) / 1e6:>8.1f}M")
print("\n== last 30 periods ==")
for r in rows[-30:]:
    n1, p1 = r["tiers"][0]
    print(f"  {r['period']} {r['date']} sales {r['sales'] / 1e6:>6.1f}M pool {r['pool'] / 1e6:>8.1f}M N1 {int(n1):>3} P1 {p1:>11,.0f} N6 {r['tiers'][5][0] / (r['sales'] / 2):.4f} tail {r['tail']}")
