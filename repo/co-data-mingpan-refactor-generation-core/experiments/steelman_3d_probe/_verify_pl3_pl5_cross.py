"""镜头: pl3 vs pl5 前3位逐期对照 — 同一物理摇奖, 应 100% 一致。

不一致 = 至少一个文件有伪迹。统计全史/测试窗一致率与不一致集中区。
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np

BASE = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery"
N_TEST = 1000


def load(name):
    with open(f"{BASE}/{name}", encoding="utf-8") as f:
        return list(reversed(json.load(f)))  # 升序


def main():
    pl3 = load("pl3_history.json")
    pl5 = load("pl5_history.json")
    m3 = {r["period"]: (r["main"], r["timestamp"]) for r in pl3}
    m5 = {r["period"]: (r["main"], r["timestamp"]) for r in pl5}
    common = sorted(set(m3) & set(m5))
    only3 = sorted(set(m3) - set(m5))
    only5 = sorted(set(m5) - set(m3))

    mismatch = []
    ts_mismatch = 0
    for p in common:
        a, ta = m3[p]
        b, tb = m5[p]
        if list(a) != list(b[:3]):
            mismatch.append({"period": p, "pl3": a, "pl5_first3": b[:3], "pl5_full": b})
        if ta != tb:
            ts_mismatch += 1
    agree = 1 - len(mismatch) / len(common)

    # 测试窗 = pl3 升序最后 1000 期
    test_periods = [r["period"] for r in pl3[-N_TEST:]]
    test_set = set(test_periods)
    mis_in_test = [m for m in mismatch if m["period"] in test_set]

    # 不一致集中区 (按年)
    by_year = {}
    for m in mismatch:
        by_year[m["period"][:4]] = by_year.get(m["period"][:4], 0) + 1

    # 测试窗内 pl3-pos3 vs pl5-pos3 同步性
    w3 = np.array([m3[p][0][2] for p in test_periods])
    w5 = np.array([m5[p][0][2] for p in test_periods if p in m5])
    sync = {
        "n": len(w5),
        "exact_match_rate": round(float((w3[: len(w5)] == w5).mean()), 6),
        "pl3_pos3_counts": np.bincount(w3, minlength=10).tolist(),
        "pl5_pos3_counts": np.bincount(w5, minlength=10).tolist(),
    }

    # 抽查最近 5 期
    recent = []
    for r in pl3[-5:]:
        p = r["period"]
        b = m5.get(p, (None, None))[0]
        recent.append({"period": p, "ts": r["timestamp"], "pl3": r["main"],
                       "pl5": b, "consistent": b is not None and list(r["main"]) == list(b[:3])})

    out = {
        "n_pl3": len(pl3), "n_pl5": len(pl5), "n_common": len(common),
        "only_in_pl3": only3[:10], "only_in_pl5": only5[:10],
        "timestamp_mismatch_count": ts_mismatch,
        "full_history_agree_rate": round(agree, 6),
        "n_mismatch": len(mismatch),
        "mismatch_by_year": by_year,
        "mismatch_examples": mismatch[:25],
        "mismatch_in_last1000_test_window": len(mis_in_test),
        "mismatch_in_test_examples": mis_in_test[:10],
        "test_window_first_period": test_periods[0],
        "test_window_last_period": test_periods[-1],
        "test_window_pos3_sync": sync,
        "recent5_spot_check": recent,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
