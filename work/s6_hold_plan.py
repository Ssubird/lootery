"""S6: what the improved crowding model is worth under the 2026 rules, whether the
stage-dependent (dynamic) part is stable, and the tickets it selects right now.

Everything scored here is OUT OF SAMPLE: models are fitted on 2014-2024 and evaluated
on 2025-2026.  The value of a ticket in a draw is what it would actually have been paid
had it been one more winner of that draw (counterfactual prize from the official rules).
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np

import ssqcrowd as sc

hist = sc.History()
rows = hist.rows
X, y, per, idx = sc.dataset(hist)
tr = (per >= "2014001") & (per <= "2024151")
te = per >= "2025001"
models = {}
for name in ("number+pattern", "number+pattern+dynamic"):
    models[name], lam = sc.fit_cv(X[tr][:, sc.COLS[name]], y[tr])
static6_cols = None

# ---------------------------------------------------------------- 1. value by bucket
print("=" * 104)
print("1. OUT-OF-SAMPLE value of choosing by predicted crowd (new rules, 2026014+; counterfactual prizes)")
print("=" * 104)
new = np.array([p >= "2026014" for p in per])
val1, val2 = [], []
for t in idx[new]:
    r = rows[t]
    special = sc.is_special(r)
    fund = sc.floating_fund(r, special)
    n1, n2 = r["tiers"][0][0], r["tiers"][1][0]
    val1.append(sc.tier1_prize(int(n1) + 1, fund, rows[t - 1]["pool"], special))
    val2.append(r["tiers"][1][1] * n2 / (n2 + 1))
val1, val2 = np.array(val1), np.array(val2)
float_rtp = (val1 + 15 * val2) / sc.OUTCOMES / 2
crowd_avg_rtp = sum(rows[t]["tiers"][0][0] * rows[t]["tiers"][0][1] + rows[t]["tiers"][1][0] * rows[t]["tiers"][1][1] for t in idx[new]) / sum(rows[t]["sales"] for t in idx[new])
print(f"  draws {new.sum()}.  Floating tiers (一+二等奖) return per yuan staked:")
print(f"    the average ticket actually sold            : {crowd_avg_rtp:6.2%}")
print(f"    a uniformly random combination (机选)        : {float_rtp.mean():6.2%}   (tier-1 prize {val1.mean() / 1e6:.2f}M, tier-2 {val2.mean() / 1e3:.0f}k)")
for name in models:
    p = sc.predict(models[name], X[new][:, sc.COLS[name]])
    print(f"  model: {name}   (rank corr with realised crowd {sc.spearman(p, y[new]):.3f})")
    edges = np.quantile(p, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for q in range(5):
        s = (p >= edges[q]) & (p <= edges[q + 1])
        print(f"    predicted-crowd quintile {q + 1}: n={s.sum():>3}  realised crowd {math.exp(np.median(y[new][s])):.2f}  "
              f"tier-1 {val1[s].mean() / 1e6:5.2f}M  tier-2 {val2[s].mean() / 1e3:4.0f}k  floating return {float_rtp[s].mean():6.2%}")
    lo = p <= np.quantile(p, 0.2)
    boot = np.random.default_rng(1).choice(np.flatnonzero(lo), size=(4000, lo.sum())).astype(int)
    ci = np.quantile(float_rtp[boot].mean(1), [0.05, 0.95])
    print(f"    lowest quintile vs random: {float_rtp[lo].mean():.2%} vs {float_rtp.mean():.2%}  (90% CI of the low quintile {ci[0]:.2%}..{ci[1]:.2%})")

# ---------------------------------------------------------------- 2. dynamic stability
print()
print("=" * 104)
print("2. Is the stage-dependent part stable?  residual crowd (after number+pattern model) vs recency, by year")
print("=" * 104)
resid = y - sc.predict(models["number+pattern"], X[:, sc.COLS["number+pattern"]])
print(f"  {'year':>6}{'n':>5}{'corr(resid, in_prev_draw)':>28}{'corr(resid, hot5)':>20}{'corr(resid, omit_mean)':>24}{'corr(resid, omit>=10)':>23}   note")
for yv in range(2017, 2027):
    s = np.array([p[:4] == str(yv) for p in per])
    if s.sum() < 50:
        continue
    c = [np.corrcoef(resid[s], X[s][:, 41 + j])[0, 1] for j in (0, 1, 4, 5)]
    print(f"  {yv:>6}{s.sum():>5}{c[0]:>+28.3f}{c[1]:>+20.3f}{c[2]:>+24.3f}{c[3]:>+23.3f}   {'out of sample' if yv >= 2025 else 'in sample'}")
print("  (a sign that holds every year, including the two out-of-sample years, is a behaviour; a sign that flips is noise)")

# ---------------------------------------------------------------- 3. current picks
print()
print("=" * 104)
t_now = len(rows)
last = rows[-1]
print(f"3. Hold-ticket candidates for the stage starting after {last['period']} ({last['date']}: {' '.join(f'{v:02d}' for v in last['reds'])} + {last['blue']:02d})")
print("=" * 104)
name = "number+pattern+dynamic"
combos = np.array(list(combinations(range(1, 34), 6)), dtype=np.int16)
state = hist.state(t_now)
pc = np.concatenate([sc.predict(models[name], sc.features(combos[i:i + 200_000], state)[:, sc.COLS[name]]) for i in range(0, len(combos), 200_000)])
ptest = sc.predict(models[name], X[te][:, sc.COLS[name]])
lo_b, hi_b = np.quantile(ptest, [0.03, 0.10])
print(f"  predicted crowd over all {len(combos):,} combinations now: p1 {math.exp(np.quantile(pc, .01)):.2f}  median {math.exp(np.median(pc)):.2f}  p99 {math.exp(np.quantile(pc, .99)):.2f}")
print(f"  selection band = 3rd..10th percentile of predictions on real out-of-sample draws: crowd {math.exp(lo_b):.2f}..{math.exp(hi_b):.2f}"
      f"  ({((pc >= lo_b) & (pc <= hi_b)).sum():,} combinations; nothing below the band is used -- that would be extrapolation)")
cand = np.flatnonzero((pc >= lo_b) & (pc <= hi_b))
rng = np.random.default_rng(int(last["period"]))
rng.shuffle(cand)
picked: list[int] = []
for i in cand:
    s = set(combos[i].tolist())
    if all(len(s & set(combos[j].tolist())) <= 1 for j in picked):
        picked.append(int(i))
    if len(picked) == 5:
        break
bpop = sc.blue_popularity([r for r in rows if "2014001" <= r["period"] <= "2026134"])
bgap = hist.blue_gap(t_now)
DYN = lambda g: 0.76 if g == 0 else 0.90 if g <= 5 else 0.99 if g <= 15 else 1.07 if g <= 30 else 1.14
bnow = {b: bpop[b] * DYN(bgap[b - 1]) for b in range(1, 17)}
border = sorted(bnow, key=bnow.get)
print("  blue popularity now (long-run x recency factor): " + "  ".join(f"{b:02d}:{bnow[b]:.2f}" for b in border))
print(f"  ten least crowded blues: {' '.join(f'{b:02d}' for b in sorted(border[:10]))}   (dropped: {' '.join(f'{b:02d}' for b in sorted(border[10:]))})")
for i in picked:
    print(f"     reds {' '.join(f'{v:02d}' for v in combos[i])}   predicted crowd {math.exp(pc[i]):.2f}x")
print("  These are NOT forecasts of the draw. Every combination has the same chance; these are simply")
print("  combinations few other people hold, so a win is shared with fewer tickets.")

# ---------------------------------------------------------------- 4. hold structures
print()
print("=" * 104)
print("4. A month of 守号 (13 draws): what each structure looks like in each regime  (fixed tiers; exact by simulation)")
print("=" * 104)
N = 1_500_000
rng = np.random.default_rng(5)
red_draw = np.argsort(rng.random((N, 33)), axis=1)[:, :6]
drawn = np.zeros((N, 33), dtype=bool)
np.put_along_axis(drawn, red_draw, True, axis=1)
blue_draw = rng.integers(0, 16, N)


def line_pay(red_hits, blue_hit, bonus6, fortune):
    pay = np.zeros(len(red_hits))
    pay[(red_hits == 5) & blue_hit] = 3000
    pay[((red_hits == 5) & ~blue_hit) | ((red_hits == 4) & blue_hit)] = 200
    pay[((red_hits == 4) & ~blue_hit) | ((red_hits == 3) & blue_hit)] = 10
    pay[(red_hits <= 2) & blue_hit] = 5 + bonus6
    if fortune:
        pay[(red_hits == 3) & ~blue_hit] = 5
    pay[red_hits == 6] = 0  # floating tiers are reported separately
    return pay


def structure(lines, mult=1):
    """lines: list of (six red indices, blue index). Returns per-regime payout arrays."""
    out = {}
    for regime, (bonus6, fortune) in {"平时": (0, False), "派奖(票>=20元)": (5, False), "福运奖期": (0, True)}.items():
        tot = np.zeros(N)
        for reds, blue in lines:
            tot += line_pay(drawn[:, reds].sum(1), blue_draw == blue, bonus6, fortune)
        out[regime] = tot * mult
    return out, 2 * len(lines) * mult


S = {
    "单式 1注 (2元)": structure([([0, 1, 2, 3, 4, 5], 0)]),
    "单式 1注x10倍 (20元)": structure([([0, 1, 2, 3, 4, 5], 0)], 10),
    "单式 5注不重号x2倍 (20元)": structure([(list(range(6 * k, 6 * k + 6)), k) for k in range(5)], 2),
    "蓝球复式 6红+10蓝 (20元)": structure([([0, 1, 2, 3, 4, 5], b) for b in range(10)]),
    "红球复式 7红+2蓝 (28元)": structure([(list(c), b) for c in combinations(range(7), 6) for b in range(2)]),
}
print(f"  {'structure':<28}{'regime':<16}{'单期中奖率':>9}{'固定奖返还率':>11}{'13期至少中1次':>12}{'13期回本>=50%':>13}{'13期固定奖>=投入':>15}{'13期见到>=200元':>14}")
for nm, (pays, cost) in S.items():
    for regime, pay in pays.items():
        if cost < 20 and regime.startswith("派奖"):
            continue
        month = pay[: N // 13 * 13].reshape(-1, 13)
        tot = month.sum(1)
        print(f"  {nm:<28}{regime:<16}{(pay > 0).mean():>9.1%}{pay.mean() / cost:>11.1%}{(tot > 0).mean():>12.1%}"
              f"{(tot >= 6.5 * cost).mean():>13.1%}{(tot >= 13 * cost).mean():>15.2%}{(month.max(1) >= 200).mean():>14.2%}")
print("  固定奖返还率 = 三至六等奖(+翻番/福运)的期望返还; 一、二等奖另计(约占 20~35 个百分点, 取决于拥挤度), 概率在 1e-6 量级")
