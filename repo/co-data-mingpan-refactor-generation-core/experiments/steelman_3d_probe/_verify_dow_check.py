"""审计: pos3 与 dow(星期几) 的列联表 + 时间戳连续性。dow 是唯一非历史开奖派生的特征。"""
import json
import numpy as np
import pandas as pd
from scipy import stats

BASE = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery/"

for name, npos in [("pl3_history.json", 3), ("3d_history.json", 3)]:
    raw = json.load(open(BASE + name, encoding="utf-8"))
    rows = list(reversed(raw))
    mains = np.array([r["main"] for r in rows], dtype=int)
    ts = pd.to_datetime([r["timestamp"] for r in rows], utc=True)
    dow = ts.dayofweek.values
    n = len(rows)
    print(f"\n===== {name} n={n} =====")
    # 时间戳连续性: 日间隔分布
    diffs = np.diff(ts.values).astype("timedelta64[D]").astype(int)
    uniq, cnt = np.unique(diffs, return_counts=True)
    print("date-diff distribution:", dict(zip(uniq.tolist(), cnt.tolist())))
    # 测试窗内
    d2 = np.diff(ts.values[-1000:]).astype("timedelta64[D]").astype(int)
    uniq2, cnt2 = np.unique(d2, return_counts=True)
    print("date-diff last1000:", dict(zip(uniq2.tolist(), cnt2.tolist())))
    # dow 分布
    print("dow counts full:", np.bincount(dow, minlength=7).tolist())
    print("dow counts last1000:", np.bincount(dow[-1000:], minlength=7).tolist())
    # pos × dow 列联表 chi-square
    for pos in range(npos):
        for scope, sl in [("full", slice(None)), ("last1000", slice(-1000, None)),
                          ("train(pre-test)", slice(None, -1000))]:
            tab = np.zeros((7, 10))
            for d, m in zip(dow[sl], mains[sl, pos]):
                tab[d, m] += 1
            keep = tab.sum(axis=1) > 0
            chi, pv, dof, _ = stats.chi2_contingency(tab[keep])
            flag = "  <-- SIGNIFICANT" if pv < 0.01 else ""
            print(f"  pos{pos+1} x dow [{scope}] chi2={chi:.2f} dof={dof} p={pv:.4g}{flag}")
