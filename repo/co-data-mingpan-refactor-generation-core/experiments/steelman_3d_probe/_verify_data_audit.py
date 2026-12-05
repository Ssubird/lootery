"""代码审计配套: pl3/pl5/3d 原始数据性质核查(真实跑, 无伪造)。

检查项:
 1. 重复期号 / 重复整行
 2. 期号连续性(每年内缺号), 时间戳重复
 3. pl3 vs pl5 同期前3位一致率(同一次摇奖应 100%)
 4. 各位数字边际分布 chi-square(全量 / 最后1000期测试窗)
 5. 一阶自相关: P(d[t]==d[t-1]) 与 0.1 的偏差; 转移矩阵 chi-square
 6. 连续整行重复(lag1 特征==标签的泄漏源)
 7. 分时代漂移: pos 数字分布按 1000 期块的 chi-square
"""
import json
import numpy as np
from scipy import stats

BASE = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery/"


def load(name):
    raw = json.load(open(BASE + name, encoding="utf-8"))
    rows = list(reversed(raw))  # 升序
    return rows


def audit(name, npos):
    rows = load(name)
    n = len(rows)
    periods = [r["period"] for r in rows]
    mains = np.array([r["main"] for r in rows], dtype=int)
    print(f"\n===== {name} n={n} =====")

    # 1 重复期号
    seen = {}
    dup_p = [p for p in periods if seen.setdefault(p, 0) or seen.update({p: 1})]
    uniq = len(set(periods))
    print(f"unique periods={uniq}  dup_count={n-uniq}")
    if n - uniq:
        from collections import Counter
        c = Counter(periods)
        print("  dups:", [(k, v) for k, v in c.items() if v > 1][:10])

    # 期号单调
    nonmono = sum(1 for i in range(1, n) if periods[i] <= periods[i-1])
    print(f"period non-monotonic steps={nonmono}")

    # 2 期号连续性: 按年份分组看缺号
    from collections import defaultdict
    by_year = defaultdict(list)
    for p in periods:
        by_year[p[:4]].append(int(p[4:]))
    gaps_total = 0
    for y in sorted(by_year):
        v = sorted(by_year[y])
        missing = (v[-1] - v[0] + 1) - len(v)
        gaps_total += missing
        if missing:
            print(f"  year {y}: range {v[0]}-{v[-1]} count={len(v)} missing={missing}")
    print(f"total missing periods within-year={gaps_total}")

    # 重复时间戳
    ts = [r["timestamp"] for r in rows]
    print(f"dup timestamps={n - len(set(ts))}")

    # 6 连续整行重复 + 连续单位重复
    full_dup = sum(1 for i in range(1, n) if (mains[i] == mains[i-1]).all())
    print(f"consecutive full-row duplicates={full_dup}")
    for pos in range(npos):
        rep = float((mains[1:, pos] == mains[:-1, pos]).mean())
        # binomial test vs 0.1
        k = int((mains[1:, pos] == mains[:-1, pos]).sum())
        pv = stats.binomtest(k, n - 1, 0.1).pvalue
        print(f"  pos{pos+1} P(d_t==d_t-1)={rep:.4f} (k={k}/{n-1}) binom p={pv:.4g}")

    # 4 边际分布
    for scope, sl in [("full", slice(None)), ("last1000", slice(-1000, None))]:
        for pos in range(npos):
            cnt = np.bincount(mains[sl, pos], minlength=10)
            chi, pv = stats.chisquare(cnt)
            flag = " <-- " if pv < 0.01 else ""
            print(f"  [{scope}] pos{pos+1} marginal chi2={chi:.2f} p={pv:.4g}{flag} counts={cnt.tolist()}")

    # 5 转移矩阵 chi-square(行=前一期数字, 列=当期)
    for pos in range(npos):
        tm = np.zeros((10, 10))
        for i in range(1, n):
            tm[mains[i-1, pos], mains[i, pos]] += 1
        chi, pv, dof, _ = stats.chi2_contingency(tm)
        flag = " <-- " if pv < 0.01 else ""
        print(f"  pos{pos+1} transition chi2={chi:.2f} dof={dof} p={pv:.4g}{flag}")

    # 7 分时代漂移: 1000 期块 x 数字 列联表
    for pos in range(npos):
        blocks = []
        for s in range(0, n - 999, 1000):
            blocks.append(np.bincount(mains[s:s+1000, pos], minlength=10))
        tab = np.array(blocks)
        chi, pv, dof, _ = stats.chi2_contingency(tab)
        flag = " <-- " if pv < 0.01 else ""
        print(f"  pos{pos+1} era-drift({len(blocks)} blocks x10) chi2={chi:.2f} dof={dof} p={pv:.4g}{flag}")
    return rows, mains, periods


pl3_rows, pl3_m, pl3_p = audit("pl3_history.json", 3)
pl5_rows, pl5_m, pl5_p = audit("pl5_history.json", 5)
d3_rows, d3_m, d3_p = audit("3d_history.json", 3)

# 3 pl3 vs pl5 同期前3位一致率
print("\n===== pl3 vs pl5 cross-check =====")
pl5_map = {p: m for p, m in zip(pl5_p, pl5_m)}
match, mismatch, shown = 0, 0, 0
mismatch_idx = []
for i, (p, m) in enumerate(zip(pl3_p, pl3_m)):
    if p in pl5_map:
        if (pl5_map[p][:3] == m).all():
            match += 1
        else:
            mismatch += 1
            mismatch_idx.append(i)
            if shown < 8:
                print(f"  MISMATCH period={p} pl3={m.tolist()} pl5={pl5_map[p].tolist()}")
                shown += 1
print(f"match={match} mismatch={mismatch}")
if mismatch_idx:
    print(f"mismatch index range: first={mismatch_idx[0]} last={mismatch_idx[-1]} (n={len(pl3_p)})")
    print(f"  → 对应期号 first={pl3_p[mismatch_idx[0]]} last={pl3_p[mismatch_idx[-1]]}")
    # 测试窗(最后1000期)内 mismatch 数
    in_test = sum(1 for i in mismatch_idx if i >= len(pl3_p) - 1000)
    print(f"  mismatch in last-1000 test window: {in_test}")
