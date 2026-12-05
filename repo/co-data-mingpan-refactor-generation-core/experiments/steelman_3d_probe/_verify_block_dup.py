"""镜头: 块复制伪迹检测 — 文件里是否存在整段重复的开奖序列(供应商回填/复制错误)。

iid 下 pl3 任意 3 连期组合重复的期望碰撞数 ~ C(7620,2)/1e9 ≈ 0.029, 出现即红旗。
同时报 pos3[t]==pos3[t-k] 重复率 (k=1..10, 期望 0.1) 与全行 main[t]==main[t-k]。
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

BASE = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery"
N_TEST = 1000
GRAM = 3


def load(name):
    with open(f"{BASE}/{name}", encoding="utf-8") as f:
        return list(reversed(json.load(f)))


def block_dups(rows, gram=GRAM):
    mains = [tuple(r["main"]) for r in rows]
    seen = defaultdict(list)
    for i in range(len(mains) - gram + 1):
        seen[tuple(mains[i:i + gram])].append(rows[i]["period"])
    dups = {str(k): v for k, v in seen.items() if len(v) > 1}
    return dups


def lag_repeat_rates(rows, n_test=N_TEST):
    mains = np.array([r["main"] for r in rows])[-n_test:]
    pos3 = mains[:, 2]
    out = {}
    for k in range(1, 11):
        out[k] = {
            "pos3_repeat_rate": round(float((pos3[k:] == pos3[:-k]).mean()), 4),
            "full_row_repeats": int((mains[k:] == mains[:-k]).all(axis=1).sum()),
        }
    return out


def main():
    pl3 = load("pl3_history.json")
    pl5 = load("pl5_history.json")
    out = {
        "pl3_3gram_block_dups_full_history": block_dups(pl3),
        "pl5_3gram_block_dups_full_history": block_dups(pl5),
        "pl3_last1000_lag_repeat": lag_repeat_rates(pl3),
        "expected_pos3_repeat_rate_iid": 0.1,
        "expected_full_row_repeats_per_lag_iid": round(N_TEST / 1000.0, 2),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
