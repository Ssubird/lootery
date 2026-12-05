"""S7: 双色球 守号 under the 2026 rules — what a held ticket returns in each regime, for
each kind of ticket, and what to hold now.

Regimes (rules of 2026-01-29, in force from 2026014; 派奖 announcement of 2026-11-02)
  平时        pool between 1亿 and 15亿
  福运奖期     pool reached 15亿 -> until it falls under 3亿: 中3红 pays 5 yuan, 二等奖 gets 80%
              of the floating fund, 一等奖 is paid from the pool
  派奖期      tickets of >= 20 yuan: 六等奖 +5 yuan, and 2000万/draw shared by their 二等奖 lines
Ticket kinds
  平均售出票   what the public actually holds (realised payouts / sales)
  随机票       a uniformly random combination (机选)
  低拥挤票     lowest fifth of predicted crowd; model fitted on 2014-2024 only, scored after
Floating tiers are valued counterfactually: what the ticket would have been paid had it
been one more winner of that draw, under the official formulas.
"""
from __future__ import annotations

import json
import math
import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

import ssqcrowd as sc

sys.stdout.reconfigure(encoding="utf-8")
hist = sc.History()
rows = hist.rows
X, y, per, idx = sc.dataset(hist)
tr = (per >= "2014001") & (per <= "2024151")
model, lam = sc.fit_cv(X[tr], y[tr])
pred = sc.predict(model, X)
new = per >= "2026014"
notice = {n["code"]: n for n in json.loads(Path(r"D:\lootery\rawdata\ssq_notice30.json").read_text(encoding="utf-8"))["result"]}
promo = {p: (int(n["z2add"] or 0), int(n["m2add"] or 0), int(n["zj6"] or 0)) for p, n in notice.items() if n.get("zj6")}

# ---------------------------------------------------------------- exact fixed tiers
C = comb(33, 6)
PR = [comb(6, k) * comb(27, 6 - k) / C for k in range(7)]          # P(k reds)
FIX = {"三等奖": (PR[5] / 16, 3000), "四等奖": (PR[5] * 15 / 16 + PR[4] / 16, 200), "五等奖": (PR[4] * 15 / 16 + PR[3] / 16, 10),
       "六等奖": ((PR[0] + PR[1] + PR[2]) / 16, 5)}
P_FY, P_T6 = PR[3] * 15 / 16, FIX["六等奖"][0]
fixed = sum(p * v for p, v in FIX.values()) / 2
print("=" * 112)
print("A. 固定奖（任何号码都一样，精确值），每 2 元一注")
print("=" * 112)
for name, (p, v) in FIX.items():
    print(f"  {name}: 概率 1/{1 / p:,.1f}  奖金 {v}  -> 每元返还 {p * v / 2:.2%}")
print(f"  合计 {fixed:.2%}；福运奖(中3红无蓝) 概率 {P_FY:.2%} x5元 -> +{P_FY * 5 / 2:.2%}；六等奖翻番 -> +{P_T6 * 5 / 2:.2%}")
print(f"  单注任意奖概率: 平时 {sum(p for p, _ in FIX.values()):.2%}，福运奖期 {sum(p for p, _ in FIX.values()) + P_FY:.2%}")

# ---------------------------------------------------------------- floating tiers, counterfactual
Q_SHARE = np.mean([z2 / rows[hist_i]["tiers"][1][0] for p, (z2, _, _) in promo.items()
                   for hist_i in [next(i for i, r in enumerate(rows) if r["period"] == p)]]) if promo else 0.64
v1, v2, vb, special, in_promo = [], [], [], [], []
for t, p in zip(idx[new], per[new]):
    r = rows[t]
    sp = sc.is_special(r)
    fund = sc.floating_fund(r, sp)
    n1, n2 = r["tiers"][0][0], r["tiers"][1][0]
    v1.append(sc.tier1_prize(int(n1) + 1, fund, rows[t - 1]["pool"], sp))
    v2.append(r["tiers"][1][1] * n2 / (n2 + 1))
    q2 = promo[p][0] if p in promo else Q_SHARE * n2             # qualified 二等奖 lines sharing the 2000万
    vb.append(min(5e6, 2e7 / (q2 + 1), max(0.0, (7e7 - r["tiers"][1][1] * n2) / (q2 + 1))))
    special.append(sp)
    in_promo.append(p in promo)
v1, v2, vb, special, in_promo = map(np.array, (v1, v2, vb, special, in_promo))
OUT = sc.OUTCOMES
f1, f2, fb = v1 / OUT / 2, 15 * v2 / OUT / 2, 15 * vb / OUT / 2      # per yuan staked
p_new = pred[new]
low = p_new <= np.quantile(p_new, 0.2)
print()
print("=" * 112)
print(f"B. 浮动奖（一、二等奖）每元返还，新规以来 {new.sum()} 期，样本外   [拥挤度模型秩相关 {sc.spearman(p_new, y[new]):.3f}，lambda={lam}]")
print("=" * 112)
print(f"  {'':<26}{'期数':>6}{'一等奖':>9}{'二等奖':>9}{'合计':>9}   {'其中低拥挤票':>12}{'一等奖':>9}{'二等奖':>9}{'合计':>9}{'90%区间':>16}")
rng = np.random.default_rng(3)
for label, sel in (("平时（非福运奖期）", ~special), ("福运奖期", special), ("全部", np.ones(len(special), bool))):
    a, b = sel, sel & low
    boot = (f1 + f2)[np.flatnonzero(b)][rng.integers(0, b.sum(), (4000, b.sum()))].mean(1)
    print(f"  {label:<26}{a.sum():>6}{f1[a].mean():>9.2%}{f2[a].mean():>9.2%}{(f1 + f2)[a].mean():>9.2%}   {b.sum():>12}{f1[b].mean():>9.2%}{f2[b].mean():>9.2%}"
          f"{(f1 + f2)[b].mean():>9.2%}{f'{np.quantile(boot, .05):.1%}..{np.quantile(boot, .95):.1%}':>16}")
nb = ~special
print(f"  二等奖特别奖（派奖期合格票分 2000万/期；合格票约占二等奖的 {Q_SHARE:.0%}），按非福运奖期估算: 随机票 +{fb[nb].mean():.2%}，低拥挤票 +{fb[nb & low].mean():.2%}"
      f"；已开出的 {in_promo.sum()} 期派奖实测: 随机票 +{fb[in_promo].mean():.2%}")


def realised(sel_periods):
    g = [r for r in rows if r["period"] in sel_periods]
    sales = sum(r["sales"] for r in g)
    paid = sum(sum(n * p for n, p in r["tiers"]) + float(r["tail"][0].replace(",", "")) * 5 for r in g)
    extra = sum(promo[r["period"]][0] * promo[r["period"]][1] + promo[r["period"]][2] * 5 for r in g if r["period"] in promo)
    return (paid + extra) / sales


per_new = set(per[new])
avg = {"平时": realised({p for p, s, q in zip(per[new], special, in_promo) if not s and not q}),
       "福运奖期": realised({p for p, s in zip(per[new], special) if s}), "派奖期": realised(set(promo))}
fy, fan = P_FY * 5 / 2, P_T6 * 5 / 2
norm, spec = ~special, special
table = {
    "平时": (avg["平时"], fixed, (f1 + f2)[norm].mean(), (f1 + f2)[norm & low].mean()),
    "福运奖期": (avg["福运奖期"], fixed + fy, (f1 + f2)[spec].mean(), (f1 + f2)[spec & low].mean()),
    "派奖期（单票≥20元）": (avg["派奖期"], fixed + fan, (f1 + f2 + fb)[norm].mean(), (f1 + f2 + fb)[norm & low].mean()),
    "派奖期（单票<20元）": (float("nan"), fixed, (f1 + f2)[norm].mean(), (f1 + f2)[norm & low].mean()),
    "福运奖+派奖同时（假设）": (float("nan"), fixed + fy + fan, (f1 + f2 + fb)[spec].mean(), (f1 + f2 + fb)[spec & low].mean()),
}
print()
print("=" * 112)
print("C. 每花 1 元拿回多少：阶段 × 票的类型")
print("=" * 112)
print(f"  {'阶段':<24}{'平均售出票':>10}   {'随机票':>8}{'=常中':>8}{'+大奖':>8}   {'低拥挤票':>8}{'=常中':>8}{'+大奖':>8}")
for label, (a, fx, fr, fl) in table.items():
    print(f"  {label:<24}{'' if a != a else format(a, '.1%'):>12}   {fx + fr:>9.1%}{fx:>9.1%}{fr:>9.1%}   {fx + fl:>9.1%}{fx:>9.1%}{fl:>9.1%}")
print("  常中 = 三至六等奖（含福运奖/翻番），一个月内基本都能兑现；大奖 = 一、二等奖，每注每期约 1/118万 的机会，期望值大但几乎兑现不到。")

# ---------------------------------------------------------------- a month of holding, exact
print()
print("=" * 112)
print("D. 守一个月（13 期）会看到什么：固定奖部分的精确分布")
print("=" * 112)


def draw_law(structure: str, regime: str) -> dict[float, float]:
    """Fixed-tier payout law of one draw. structure: 'single' (1 line) or 'blue10' (6 reds + 10 blues)."""
    fy_on, fan_on = regime in ("福运奖期",), regime in ("派奖期",)

    def line(h: int, blue: bool) -> float:
        if h == 6:
            return 0.0                                        # floating tiers reported separately
        if h == 5:
            return 3000.0 if blue else 200.0
        if h == 4:
            return 200.0 if blue else 10.0
        if h == 3:
            return 10.0 if blue else (5.0 if fy_on else 0.0)
        return (5.0 + (5.0 if fan_on else 0.0)) if blue else 0.0

    law: dict[float, float] = {}
    for h in range(7):
        if structure == "single":
            cases = ((1 / 16, line(h, True)), (15 / 16, line(h, False)))
        else:
            cases = ((10 / 16, line(h, True) + 9 * line(h, False)), (6 / 16, 10 * line(h, False)))
        for p, v in cases:
            law[v] = law.get(v, 0.0) + PR[h] * p
    return law


def month(law: dict[float, float], n: int = 13):
    size = int(max(law)) + 1
    pmf = np.zeros(size)
    for v, p in law.items():
        pmf[int(v)] += p
    out = np.array([1.0])
    for _ in range(n):
        out = np.clip(fftconvolve(out, pmf), 0, None)
    return out / out.sum()


print(f"  {'结构':<24}{'阶段':<10}{'每期中奖率':>10}{'月投入':>8}{'月返还均值':>10}{'整月不中':>9}{'返还≥一半':>10}{'返还≥投入':>10}{'见到≥200元':>11}{'中位返还':>9}")
for name, structure, cost in (("单式 1 注 (2元)", "single", 2), ("6红+10蓝 复式 (20元)", "blue10", 20)):
    for regime in ("平时", "福运奖期", "派奖期"):
        if cost < 20 and regime == "派奖期":
            continue
        law = draw_law(structure, regime)
        m = month(law)
        x = np.arange(len(m))
        cdf = np.cumsum(m)
        single200 = 1 - (1 - sum(p for v, p in law.items() if v >= 200)) ** 13
        print(f"  {name:<24}{regime:<10}{1 - law.get(0.0, 0):>11.1%}{13 * cost:>9}{(x * m).sum():>11.1f}{m[0]:>10.1%}{m[x >= 6.5 * cost].sum():>10.1%}"
              f"{m[x >= 13 * cost].sum():>10.2%}{single200:>11.2%}{int(np.searchsorted(cdf, 0.5)):>10}")
p6 = 13 / C
print(f"  一个月内红球全中（一/二等奖）的机会: 同一组红球 {p6:.5%}（约 1/{1 / p6:,.0f}），与买几个蓝球无关；6红+10蓝 时其中 10/16 是一等奖+9注二等奖。")

# ---------------------------------------------------------------- hold vs re-pick
print()
print("=" * 112)
print("E. 守一个月号码会不会“变热门”：按模型预测的拥挤度，起点选在低拥挤带，之后 12 期不换")
print("=" * 112)
name = "number+pattern+dynamic"
band = np.quantile(pred[per >= "2025001"], [0.03, 0.10])
rng = np.random.default_rng(9)
starts = [i for i in range(len(rows) - 320, len(rows) - 13, 13)]
drift = []
for t0 in starts:
    cand = np.sort(np.array([rng.choice(33, 6, replace=False) + 1 for _ in range(6000)]), axis=1)
    p0 = sc.predict(model, sc.features(cand, hist.state(t0)))
    held = cand[(p0 >= band[0]) & (p0 <= band[1])][:40]
    if len(held) < 10:
        continue
    drift.append([sc.predict(model, sc.features(held, hist.state(t0 + j))).mean() for j in range(13)])
drift = np.exp(np.array(drift))
print(f"  起点 {len(drift)} 个（最近约 300 期，每 13 期一个），每个起点 10-40 张低拥挤票")
print("  持有第几期:   " + "".join(f"{j:>7}" for j in (0, 1, 2, 3, 4, 6, 8, 10, 12)))
print("  预测拥挤度:   " + "".join(f"{drift[:, j].mean():>7.3f}" for j in (0, 1, 2, 3, 4, 6, 8, 10, 12)))
print(f"  月内平均 {drift[:, 1:].mean():.3f}，比起点 {drift[:, 0].mean():.3f} 高 {drift[:, 1:].mean() / drift[:, 0].mean() - 1:+.1%}；随机票平均约 {math.exp(np.median(pred[new])):.2f}")

# ---------------------------------------------------------------- now
t_now = len(rows)
last = rows[-1]
print()
print("=" * 112)
print(f"F. 现在（{last['period']} {last['date']} 之后）：阶段状态与守号票")
print("=" * 112)
done = sorted(promo)
fan_paid = sum(v[2] * 5 for v in promo.values())
rate = np.mean([promo[p][2] * 5 for p in done[-5:]]) if done else 0
left_draws = (8.4e8 - fan_paid) / rate if rate else 0
print(f"  派奖: 已开 {len(done)} 期（{done[0]}..{done[-1]}）；二等奖特别奖共 18 期，到 {int(done[0]) + 17} 期止；"
      f"六等奖翻番已派 {fan_paid / 1e8:.2f} 亿 / 8.4 亿，按近 5 期每期 {rate / 1e6:.0f} 万×100 估算还能派约 {left_draws:.0f} 期")
pool = last["pool"]
g = [r for r in rows if r["period"] >= "2026076"]
inc = np.diff([r["pool"] for r in g])
path = np.cumsum(np.random.default_rng(7).choice(inc[-45:], size=(20000, 150), replace=True), axis=1)
hit = np.where((path >= 1.5e9 - pool).any(1), (path >= 1.5e9 - pool).argmax(1) + 1, 999)
print(f"  奖池 {pool / 1e8:.2f} 亿；距福运奖启动线 15 亿还差 {(1.5e9 - pool) / 1e8:.2f} 亿；按近 45 期奖池变动自助抽样: 还需 "
      f"{np.quantile(hit, .1):.0f} / {np.median(hit):.0f} / {np.quantile(hit, .9):.0f} 期（10% / 中位 / 90%），每周 3 期")
combos = np.sort(np.array([rng.choice(33, 6, replace=False) + 1 for _ in range(60000)]), axis=1)
pc = sc.predict(model, sc.features(combos, hist.state(t_now)))
ok = np.flatnonzero((pc >= band[0]) & (pc <= band[1]))
picked: list[int] = []
for i in ok:
    s = set(combos[i].tolist())
    if all(len(s & set(combos[j].tolist())) <= 1 for j in picked):
        picked.append(int(i))
    if len(picked) == 5:
        break
bpop = sc.blue_popularity([r for r in rows if r["period"] >= "2014001"])
gap = hist.blue_gap(t_now)
factor = lambda v: 0.76 if v == 0 else 0.90 if v <= 5 else 0.99 if v <= 15 else 1.07 if v <= 30 else 1.14
bnow = {b: bpop[b] * factor(gap[b - 1]) for b in range(1, 17)}
order = sorted(bnow, key=bnow.get)
print(f"  低拥挤带 = 样本外预测的第 3~10 百分位（拥挤度 {math.exp(band[0]):.2f}~{math.exp(band[1]):.2f}）。从中随机取的 5 组红球（互相最多重 1 个号）:")
for i in picked:
    print(f"     {' '.join(f'{v:02d}' for v in combos[i])}   预测拥挤度 {math.exp(pc[i]):.2f}")
print(f"  蓝球按“长期人气 × 近期出没出”从冷到热: " + " ".join(f"{b:02d}({bnow[b]:.2f})" for b in order))
print(f"  十个蓝球取: {' '.join(f'{b:02d}' for b in sorted(order[:10]))}")
print("  以上不是对开奖的预测：任何组合中奖概率相同，这些只是买的人少，中了分得多。")
