"""G2: stage control — the full optimisation report (replaces the first report).

1. presets vs the ways people actually play          6. promotion (派奖) tables
2. frontier: target x budget                         7. a year = 12 stages
3. what the menu is worth (选3/4/5 only, +选1/选2, 复式)   8. what the policy looks like
4. stage length                                      9. replay on real draws, project numbers
5. hybrid: a 选5 line every draw + controlled 选3/选4
"""
from __future__ import annotations

import sys
import time

import numpy as np

import stagectl as sc

sys.stdout.reconfigure(encoding="utf-8")
U = sc.UNIT
N, B = 30, 360
t0 = time.time()


def stats(name, bets, policy, budget, target, draws=N):
    mass, staked, loss = sc.forward(bets, policy, budget, draws)
    x = np.arange(len(mass)) * U - budget
    cdf = np.cumsum(mass)
    q = lambda a: float(x[min(int(np.searchsorted(cdf, a)), len(x) - 1)])
    return {"name": name, "goal": float(mass[x >= target].sum()), "profit": float(mass[x > 0].sum()), "half": float(mass[x <= -budget / 2].sum()),
            "bust": float(mass[x <= -0.9 * budget].sum()), "big": float(mass[x >= 500].sum()), "staked": staked, "loss": loss,
            "q10": q(0.10), "med": q(0.5), "q90": q(0.90), "mass": mass}


def show(title, rows, note=""):
    print()
    print("=" * 128)
    print(title)
    print("=" * 128)
    print(f"  {'策略':<40}{'达标':>8}{'阶段盈利':>8}{'亏≥50%':>8}{'亏≥90%':>8}{'净赚≥500':>9}{'平均投入':>8}{'平均亏损':>8}{'P10':>7}{'中位':>7}{'P90':>7}")
    for r in rows:
        print(f"  {r['name']:<40}{r['goal']:>9.1%}{r['profit']:>10.1%}{r['half']:>9.1%}{r['bust']:>9.1%}{r['big']:>10.2%}{r['staked']:>10.0f}{r['loss']:>10.0f}"
              f"{r['q10']:>+8.0f}{r['med']:>+8.0f}{r['q90']:>+8.0f}")
    if note:
        print("  " + note)


def best(bets, budget, target, draws=N, must=False, name=None):
    V, policy, top = sc.solve(bets, budget, draws, target, must_play=must)
    r = stats(name or f"目标≥+{target:g}", bets, policy, budget, target, draws)
    assert abs(r["goal"] - V[draws, int(round(budget / U))]) < 1e-6, "forward pass disagrees with the DP value"
    r["policy"] = policy
    return r


M345 = sc.menu()                                             # 选3/选4/选5, 1-3 disjoint lines, 复式
M345s = sc.menu(fushi=False, tickets=(1, 2))                 # the simple menu of the first report
M12345 = sc.menu(plays=(1, 2, 3, 4, 5))
print(f"menus: 选3/4/5 = {len(M345)} bets; 加选1/选2 = {len(M12345)} bets")

# ---------------------------------------------------------------- 1
fushi6 = sc.make_bet("选5 六码复式 12元/期 (现用)", "fushi", 5, 1, 6, 1, 0, sc.PRIZE, sc.PRIZE)
six5 = sc.make_bet("选5 六注不重号 12元/期", "lines", 5, 6, 30, 1, 0, sc.PRIZE, sc.PRIZE)
six4 = sc.make_bet("选4 六注不重号 12元/期", "lines", 4, 6, 24, 1, 0, sc.PRIZE, sc.PRIZE)
x3 = sc.make_bet("选3 单注x6 12元/期", "lines", 3, 1, 3, 6, 0, sc.PRIZE, sc.PRIZE)
flat = [stats(b.label, [b], sc.flat_policy(b, N, B), B, 1) for b in (fushi6, six5, six4, x3)]
presets = {G: best(M345, B, G, name=f"最优控制 目标≥+{G}") for G in (1, 50, 100, 300)}
show(f"1. 一个阶段 = {N} 期，预算(=止损线) {B} 元，菜单 = 选3/选4/选5（单式多注 + 复式 + 倍投）   [精确计算]", flat + list(presets.values()))

# ---------------------------------------------------------------- 2
print()
print("=" * 128)
print("2. 达标概率前沿：目标 × 预算（30 期，选3/4/5 菜单）；括号内是公平游戏下的理论上限 B/(B+G)")
print("=" * 128)
targets = (1, 20, 50, 100, 200, 300, 500, 1000)
print(f"  {'预算':>6}" + "".join(f"{'≥+' + str(g):>15}" for g in targets))
for budget in (180, 360, 720):
    line = f"  {budget:>6}"
    for g in targets:
        r = presets[g] if budget == B and g in presets else best(M345, budget, g)
        line += f"{r['goal']:>8.1%}({budget / (budget + g):>4.0%}) "
    print(line, flush=True)

# ---------------------------------------------------------------- 3
rows = []
for g in (1, 50, 100, 300):
    rows.append(best(M345s, B, g, name=f"选3/4/5 仅单式1-2注  目标≥+{g}"))
    rows.append(dict(presets[g], name=f"选3/4/5 +3注+复式     目标≥+{g}"))
    rows.append(best(M12345, B, g, name=f"再加选1/选2            目标≥+{g}"))
show("3. 菜单值多少：同样 360 元 / 30 期", rows)

# ---------------------------------------------------------------- 4
rows = [best(M345, B, g, draws=n, name=f"{n} 期  目标≥+{g}") for g in (1, 100) for n in (7, 13, 30, 60, 90)]
show("4. 阶段长度：同样 360 元预算，期数不同（期数多 = 机会多，但不是越长越好的线性关系）", rows)

# ---------------------------------------------------------------- 5
H = sc.menu(side=5)
rows = []
for g in (1, 50, 100, 300):
    rows.append(best(H, B, g, name=f"每期带1注选5，达标即停      目标≥+{g}"))
    rows.append(best(H, B, g, must=True, name=f"每期带1注选5，30期买满     目标≥+{g}"))
show("5. 混合打法：每期固定 1 注选5（保留大奖），其余用选3/选4/选5 做阶段控制", rows,
     note="“净赚≥500”一列就是保留下来的选5大奖机会。")
hybrid = rows

# ---------------------------------------------------------------- 6
rows = []
for promo in sc.PROMOS:
    for g in (1, 100, 300):
        rows.append(best(sc.menu(promo=promo), B, g, name=f"{promo}  选3/4/5  目标≥+{g}"))
    rows.append(best(sc.menu(plays=(1, 2, 3, 4, 5), promo=promo), B, 100, name=f"{promo}  加选1/选2 目标≥+100"))
show("6. 派奖期（历史上出现过的四种奖表）：同样 360 元 / 30 期", rows,
     note="2026式要求单票≥20元才有加奖（程序已按此处理）；2021/2023式按“所有中奖票都加奖”计算，这是根据当期开奖数据做的假设。")

# ---------------------------------------------------------------- 7
print()
print("=" * 128)
print("7. 一年 = 12 个阶段（每阶段重新拿 360 元，互不相干）   [精确卷积]")
print("=" * 128)
print(f"  {'策略':<40}{'年投入均值':>10}{'年亏损均值':>10}{'全年盈利概率':>12}{'年净值 P10':>11}{'中位':>8}{'P90':>8}{'盈利月数均值':>12}")
for r in flat[:1] + flat[3:] + list(presets.values()) + [hybrid[2], hybrid[4]]:
    law, offset = sc.chain(r["mass"], B, 12)
    x = np.arange(len(law)) * U + offset
    cdf = np.cumsum(law)
    q = lambda a: float(x[min(int(np.searchsorted(cdf, a)), len(x) - 1)])
    print(f"  {r['name']:<40}{12 * r['staked']:>12.0f}{12 * r['loss']:>12.0f}{law[x > 0].sum():>13.1%}{q(.1):>+12.0f}{q(.5):>+9.0f}{q(.9):>+9.0f}{12 * r['profit']:>12.1f}")

# ---------------------------------------------------------------- 8
print("\n8. 策略长什么样：一直不中时每期的下注（任何一期中奖后按新余额重新查表）")
for g in (1, 50, 100):
    policy, wallet, steps = presets[g]["policy"], int(B / U), []
    for j in range(N):
        i = policy[N - j][min(wallet, policy.shape[1] - 1)]
        if i < 0:
            steps.append("停")
            break
        steps.append(f"{M345[i].label}({M345[i].cost * U:.0f}元)")
        wallet -= M345[i].cost
    print(f"  目标≥+{g}: " + " → ".join(steps[:14]) + (" …" if len(steps) > 14 else ""))
    used = {}
    mass = np.zeros(policy.shape[1]); mass[int(B / U)] = 1.0
    for d in range(N, 0, -1):
        live = np.flatnonzero(mass > 0)
        new = np.zeros(len(mass))
        for i in np.unique(policy[d][live]):
            src = live[policy[d][live] == i]
            if i < 0:
                new[src] += mass[src]
                continue
            b = M345[i]
            used[f"选{b.play}"] = used.get(f"选{b.play}", 0.0) + mass[src].sum() * b.cost * U
            np.add.at(new, np.minimum(src[:, None] - b.cost + b.pay[None, :], len(mass) - 1), mass[src][:, None] * b.prob[None, :])
        mass = new
    total = sum(used.values())
    print("      钱花在哪: " + "  ".join(f"{k} {v / total:.0%}" for k, v in sorted(used.items())))

# ---------------------------------------------------------------- 9
z = np.load(r"D:\lootery\work\project_lines.npz")
periods = [str(p) for p in z["periods"]]
actual = z["actual"].astype(np.int64)
T = len(periods)
first = int(np.argmax(~np.isnan(z["fusion_line"]).any(1)))
rng = np.random.default_rng(11)
picks = {"项目融合线": np.argsort(-np.nan_to_num(z["fusion_line"], nan=-1e9), axis=1, kind="stable"),
         "项目命盘线": np.argsort(-np.nan_to_num(z["mingpan_line"], nan=-1e9), axis=1, kind="stable"),
         "随机号(对照)": np.argsort(rng.random(actual.shape), axis=1)}
print()
print("=" * 128)
print(f"9. 真实历史回放（{periods[first]}..{periods[-1]}，现行奖表）：每阶段从 {B} 元开始，号码取自项目各线；右侧为理论值")
print("=" * 128)
print(f"  {'策略':<30}{'号码来源':<14}{'阶段数':>6}{'盈利阶段':>9}{'达标':>8}{'平均净值':>9}{'平均投入':>9}{'最差':>7}{'最好':>8} | {'滚动起点':>8}{'盈利':>8} | {'理论盈利':>8}{'理论净值':>9}")
cases = [("选5 六码复式 (现用)", [fushi6], sc.flat_policy(fushi6, N, B), 1, flat[0])]
cases += [(f"最优控制 目标≥+{g}", M345, presets[g]["policy"], g, presets[g]) for g in (1, 50, 100, 300)]
cases += [("带选5·达标即停 目标≥+100", H, hybrid[4]["policy"], 100, hybrid[4])]
for name, bets, policy, target, theory in cases:
    for src, pk in picks.items():
        a = np.array([sc.replay(bets, policy, B, N, pk, actual, s) for s in range(first, T - N + 1, 30)])
        b = np.array([sc.replay(bets, policy, B, N, pk, actual, s) for s in range(first, T - N + 1, 5)])
        print(f"  {name:<30}{src:<14}{len(a):>8}{(a[:, 0] > 0).mean():>10.1%}{(a[:, 0] >= target).mean():>9.1%}{a[:, 0].mean():>+11.0f}{a[:, 1].mean():>11.0f}"
              f"{a[:, 0].min():>+9.0f}{a[:, 0].max():>+9.0f} | {len(b):>10}{(b[:, 0] > 0).mean():>9.1%} | {theory['profit']:>9.1%}{-theory['loss']:>+10.0f}")
print(f"\ntotal {time.time() - t0:.0f}s")
