"""K3: 选3/选4/选5 structure optimiser for a STAGE (default 30 draws), current prize table.

Expected value is fixed by the prize table (about -43% for every structure), so the
only thing a structure can change is the SHAPE of a stage's result.  That shape differs
enormously, and it is exactly what "阶段性" play selects on:

  P(stage ends in profit)   median result   chance of a big stage   how often you cash anything

Everything is exact: per-draw payout law by enumeration over the multivariate
hypergeometric, stage law by N-fold convolution.
"""
from __future__ import annotations

import sys
from math import comb

import numpy as np
from scipy.signal import fftconvolve

from common import law_groups

PRIZE = {1: {1: 4.5}, 2: {2: 19}, 3: {3: 52, 2: 3}, 4: {4: 93, 3: 5, 2: 3}, 5: {5: 1000, 4: 20, 3: 3},
         6: {6: 2880, 5: 30, 4: 10, 3: 3}}


def pz(k, h):
    return PRIZE[k].get(h, 0)


def disjoint(k, m, mult=1):
    return law_groups([k] * m, lambda hv: mult * sum(pz(k, h) for h in hv)), 2 * m * mult


def fushi(k, n):
    def pay(hv):
        h = hv[0]
        return sum(comb(h, j) * comb(n - h, k - j) * pz(k, j) for j in range(min(h, k) + 1) if k - j <= n - h)
    return law_groups([n], pay), 2 * comb(n, k)


def dantuo(k, d, t):
    def pay(hv):
        a, b = hv
        need = k - d
        return sum(comb(b, j) * comb(t - b, need - j) * pz(k, a + j) for j in range(min(b, need) + 1) if need - j <= t - b)
    return law_groups([d, t], pay), 2 * comb(t, k - d)


def mixed(spec):
    """spec: list of (k, count) disjoint single tickets across plays."""
    ks = [k for k, c in spec for _ in range(c)]
    return law_groups(ks, lambda hv: sum(pz(k, h) for k, h in zip(ks, hv))), 2 * len(ks)


def stage(law, n):
    """N-fold convolution on a 0.5-yuan lattice (选一 pays 4.5)."""
    step = 0.5
    size = int(round(max(law) / step)) + 1
    pmf = np.zeros(size)
    for v, p in law.items():
        pmf[int(round(v / step))] += p
    out = np.array([1.0])
    base = pmf
    e = n
    while e:
        if e & 1:
            out = np.clip(fftconvolve(out, base), 0, None)
        e >>= 1
        if e:
            base = np.clip(fftconvolve(base, base), 0, None)
    out /= out.sum()
    return np.arange(len(out)) * step, out


def describe(name, law, cost, n):
    x, p = stage(law, n)
    total = cost * n
    cdf = np.cumsum(p)
    q = lambda a: float(x[np.searchsorted(cdf, a)])
    ev = float((x * p).sum())
    p_any = 1 - law.get(0, 0.0)
    return {
        "name": name, "cost": cost, "stage_cost": total, "rtp": ev / total,
        "p_any_draw": p_any, "blank_stage": (1 - p_any) ** n,
        "p_profit": float(p[x > total].sum()), "p_half_back": float(p[x >= total / 2].sum()),
        "med": q(0.5) - total, "q10": q(0.10) - total, "q90": q(0.90) - total,
        "p_double": float(p[x >= 2 * total].sum()), "p_big": float(p[x >= total + 500].sum()),
        "max_draw": max(law),
    }


def table(title, items, n):
    print()
    print("=" * 132)
    print(f"{title}   (stage = {n} draws)")
    print("=" * 132)
    print(f"  {'structure':<30}{'元/期':>6}{'阶段投入':>8}{'RTP':>7}{'单期中奖率':>9}{'整段颗粒无收':>11}"
          f"{'阶段盈利P':>9}{'回本≥50%':>9}{'净值P10':>8}{'中位':>7}{'P90':>7}{'翻倍P':>7}{'净赚≥500':>9}{'单期最高':>9}")
    rows = [describe(name, law, cost, n) for name, (law, cost) in items]
    for r in rows:
        print(f"  {r['name']:<30}{r['cost']:>6.0f}{r['stage_cost']:>8.0f}{r['rtp']:>7.1%}{r['p_any_draw']:>9.1%}{r['blank_stage']:>11.2%}"
              f"{r['p_profit']:>9.1%}{r['p_half_back']:>9.1%}{r['med']:>8.0f}{r['q10']:>7.0f}{r['q90']:>7.0f}"
              f"{r['p_double']:>7.2%}{r['p_big']:>9.2%}{r['max_draw']:>9.0f}")
    return rows


N = int(sys.argv[1]) if len(sys.argv) > 1 else 30

table("A. 单注 2 元/期：每个玩法自身的形状", [
    ("选1 单注", disjoint(1, 1)), ("选2 单注", disjoint(2, 1)), ("选3 单注", disjoint(3, 1)),
    ("选4 单注", disjoint(4, 1)), ("选5 单注", disjoint(5, 1)), ("选6 单注", disjoint(6, 1)),
], N)

table("B. 12 元/期：选5 的六种买法（你现在用的是第一行）", [
    ("选5 六码复式(现用)", fushi(5, 6)),
    ("选5 六注不重号", disjoint(5, 6)),
    ("选5 4胆+6拖", dantuo(5, 4, 6)),
    ("选5 3胆+4拖", dantuo(5, 3, 4)),
    ("选5 单注x6倍", disjoint(5, 1, 6)),
    ("选5 三注不重号x2倍", disjoint(5, 3, 2)),
], N)

table("C. 12 元/期：选4 / 选3 / 混合", [
    ("选4 六注不重号", disjoint(4, 6)),
    ("选4 3胆+6拖", dantuo(4, 3, 6)),
    ("选4 2胆+4拖", dantuo(4, 2, 4)),
    ("选4 单注x6倍", disjoint(4, 1, 6)),
    ("选3 六注不重号", disjoint(3, 6)),
    ("选3 2胆+6拖", dantuo(3, 2, 6)),
    ("选3 1胆+4拖", dantuo(3, 1, 4)),
    ("选3 单注x6倍", disjoint(3, 1, 6)),
    ("混合 选3x2+选4x2+选5x2", mixed([(3, 2), (4, 2), (5, 2)])),
    ("混合 选4x4+选5x2", mixed([(4, 4), (5, 2)])),
    ("混合 选3x3+选5x3", mixed([(3, 3), (5, 3)])),
], N)

table("D. 复式对照（成本不同，看形状）", [
    ("选3 四码复式", fushi(3, 4)), ("选3 五码复式", fushi(3, 5)),
    ("选4 五码复式", fushi(4, 5)), ("选4 六码复式", fushi(4, 6)),
    ("选5 六码复式", fushi(5, 6)), ("选5 七码复式", fushi(5, 7)),
], N)

# ---- same monthly money, different pacing: is it better to spread or to concentrate?
print()
print("=" * 132)
print("E. 同样 360 元/月：天天买 vs 集中买（选5 六注不重号为例）")
print("=" * 132)
law, cost = disjoint(5, 6)
for days, mult in ((30, 1), (15, 2), (10, 3), (5, 6), (1, 30)):
    lw = {v * mult: p for v, p in law.items()}
    r = describe(f"{days} 期 x {mult} 倍", lw, cost * mult, days)
    print(f"  {r['name']:<16} 投入 {r['stage_cost']:>4.0f}  阶段盈利P {r['p_profit']:>6.1%}  颗粒无收 {r['blank_stage']:>7.2%}  "
          f"净值 P10/中位/P90 {r['q10']:>5.0f}/{r['med']:>5.0f}/{r['q90']:>5.0f}  净赚≥500 {r['p_big']:>6.2%}")

# ---- promotion windows actually seen in the data
print()
print("=" * 132)
print("F. 派奖窗口（数据里真实出现过的三次）对 RTP 的影响")
print("=" * 132)
base = PRIZE


def rtp(table_):
    out = {}
    for k, tiers in table_.items():
        tot = comb(80, k)
        out[k] = sum(comb(20, h) * comb(60, k - h) / tot * v for h, v in tiers.items()) / 2
    return out


now = rtp(base)
promos = {
    "2021-06-16~07-17 (32期)": {1: {1: 5}, 2: {2: 21}, 3: {3: 60, 2: 3}, 4: {4: 140, 3: 5, 2: 3}, 5: {5: 1300, 4: 21, 3: 3}, 6: {6: 4000, 5: 30, 4: 10, 3: 3}},
    "2022-05-20~07-01 (43期)": {1: {1: 5}, 2: {2: 23}, 3: {3: 53, 2: 3}, 4: {4: 100, 3: 5, 2: 3}, 5: {5: 1400, 4: 21, 3: 3}, 6: {6: 5000, 5: 30, 4: 10, 3: 3}},
    "2023-06-08~06-26 (19期)": {1: {1: 4.6}, 2: {2: 23}, 3: {3: 70, 2: 3}, 4: {4: 100, 3: 5, 2: 3}, 5: {5: 1400, 4: 21, 3: 3}, 6: {6: 5000, 5: 30, 4: 10, 3: 3}},
}
print(f"  {'':<26}" + "".join(f"{'选' + str(k):>9}" for k in range(1, 7)))
print(f"  {'当前奖表(2025-12-30起)':<26}" + "".join(f"{now[k]:>9.2%}" for k in range(1, 7)))
for lab, tb in promos.items():
    r = rtp(tb)
    print(f"  {lab:<26}" + "".join(f"{r[k]:>9.2%}" for k in range(1, 7)))
