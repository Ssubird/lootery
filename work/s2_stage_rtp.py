"""S2: realised return by regime, promotion windows from the sales series, cap onset."""
from __future__ import annotations

import datetime as dt

import numpy as np

from common import load_ssq

rows = load_ssq()
for r in rows:
    r["tailn"] = float(r["tail"][0].replace(",", ""))
    r["paid"] = sum(n * p for n, p in r["tiers"]) + r["tailn"] * 5
    r["d"] = dt.date.fromisoformat(r["date"])


def rtp(group, label):
    s = sum(r["sales"] for r in group)
    parts = [sum(r["tiers"][i][0] * r["tiers"][i][1] for r in group) / s for i in range(6)]
    fy = sum(r["tailn"] * 5 for r in group) / s
    tot = sum(parts) + fy
    print(f"  {label:<34} n={len(group):>4} RTP {tot:6.2%} | T1 {parts[0]:6.2%} T2 {parts[1]:5.2%} T3 {parts[2]:5.2%} T4 {parts[3]:5.2%} "
          f"T5 {parts[4]:5.2%} T6 {parts[5]:5.2%} 福运 {fy:5.2%} | pool {group[0]['pool'] / 1e8:5.1f}亿 -> {group[-1]['pool'] / 1e8:5.1f}亿")


def sel(a, b):
    return [r for r in rows if a <= r["period"] <= b]


print("== realised return to ALL players, by regime ==")
rtp(sel("2023001", "2023151"), "2023 (old rules)")
rtp(sel("2024001", "2024151"), "2024 (old rules)")
rtp(sel("2025001", "2025151"), "2025 (old rules)")
rtp(sel("2026001", "2026013"), "2026 001-013 (before 福运奖)")
rtp(sel("2026014", "2026075"), "2026 014-075 福运奖 ON")
rtp(sel("2026076", "2026127"), "2026 076-127 福运奖 OFF")
rtp(sel("2026128", "2026133"), "2026 128-133 (sales jump)")

print("\n== tier-1 total payout: max by window (is the 1亿 cap new?) ==")
for a, b in (("2025001", "2025151"), ("2026001", "2026013"), ("2026014", "2026075"), ("2026076", "2026133")):
    g = sel(a, b)
    tot = [(r["tiers"][0][0] * r["tiers"][0][1], r["period"], int(r["tiers"][0][0])) for r in g]
    tot.sort(reverse=True)
    print(f"  {a}-{b}: top totals " + ", ".join(f"{t / 1e6:.1f}M({p},N={n})" for t, p, n in tot[:5]))

print("\n== many-winner draws since 2026014: prize per winner ==")
for r in sel("2026014", "2026133"):
    n1, p1 = r["tiers"][0]
    if n1 >= 14:
        print(f"  {r['period']} {r['date']} N1={int(n1):>3} P1={p1:>10,.0f} total={n1 * p1 / 1e6:>7.2f}M N2={int(r['tiers'][1][0])}")

print("\n== promotion windows from sales: same weekday, ratio to trailing 8-week median ==")
for year in ("2022", "2023", "2024", "2025", "2026"):
    g = [r for r in rows if r["period"][:4] == year]
    out = []
    for i, r in enumerate(g):
        prev = [x["sales"] for x in g[max(0, i - 24):i] if x["d"].weekday() == r["d"].weekday()]
        if len(prev) < 5:
            continue
        ratio = r["sales"] / np.median(prev)
        out.append((r, ratio))
    hot = [(r, x) for r, x in out if x > 1.12]
    if hot:
        first, last = hot[0][0], hot[-1][0]
        late = [(r, x) for r, x in hot if r["d"].month >= 10]
        if late:
            print(f"  {year}: autumn jump starts {late[0][0]['period']} {late[0][0]['date']} (x{late[0][1]:.2f}); "
                  f"periods >1.12x in Oct-Dec: {len(late)}; last {late[-1][0]['period']} {late[-1][0]['date']}")
    seq = [(r["period"], r["date"][5:], round(r["sales"] / 1e6)) for r in g if r["d"].month >= 10 and r["d"] >= dt.date(int(year), 10, 20)]
    print("     sales(M) from Oct 20: " + " ".join(f"{p[4:]}:{s}" for p, d, s in seq[:34]))

print("\n== pool trajectory since the 福运奖 stopped, and a restart projection ==")
g = sel("2026076", "2026133")
inc = np.diff([r["pool"] for r in g])
print(f"  periods {len(g)}, pool {g[0]['pool'] / 1e8:.2f}亿 -> {g[-1]['pool'] / 1e8:.2f}亿, mean change {inc.mean() / 1e6:+.1f}M/period (sd {inc.std() / 1e6:.1f}M)")
last30 = inc[-30:]
print(f"  last 30 periods mean change {last30.mean() / 1e6:+.1f}M; since sales jump (6) {inc[-6:].mean() / 1e6:+.1f}M")
need = 1.5e9 - g[-1]["pool"]
rng = np.random.default_rng(7)
hits = []
for _ in range(20000):
    path = np.cumsum(rng.choice(inc[-45:], size=120, replace=True))
    idx = np.argmax(path >= need) if (path >= need).any() else 999
    hits.append(idx + 1)
hits = np.array(hits)
print(f"  to reach 15亿 need {need / 1e8:.2f}亿: bootstrap periods p10 {np.quantile(hits, .1):.0f} / median {np.median(hits):.0f} / p90 {np.quantile(hits, .9):.0f}")
last_d = g[-1]["d"]
for q in (0.1, 0.5, 0.9):
    k = int(np.quantile(hits, q))
    print(f"    p{int(q * 100)}: ~{last_d + dt.timedelta(days=round(k * 7 / 3))}")

print("\n== per-ticket any-prize rate, observed (all tiers incl 福运) ==")
for a, b, lab in (("2026014", "2026075", "福运奖 ON"), ("2026076", "2026133", "OFF")):
    g = sel(a, b)
    wins = sum(sum(n for n, _ in r["tiers"]) + r["tailn"] for r in g)
    tix = sum(r["sales"] for r in g) / 2
    print(f"  {lab}: winners/tickets = {wins / tix:.4f}")
