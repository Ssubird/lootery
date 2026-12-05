# -*- coding: utf-8 -*-
"""追查 freq240 反向偏差: 被开出数字在过去240期的出现次数是否系统性 != 24。
对 pl3/fc3d 全三位、全史(t>=240)与最后1000期分别检验。iid 下 E[count]=24。"""
from __future__ import annotations

import json
import numpy as np

RAW = "F:/桌面/彩票预测/co-llm/data/raw/multi_lottery"
W = 240
N_TEST = 1000


def load(name: str) -> np.ndarray:
    with open(f"{RAW}/{name}", encoding="utf-8") as f:
        raw = json.load(f)
    return np.array([r["main"] for r in reversed(raw)], dtype=int)


def drawn_digit_past_count(seq: np.ndarray) -> np.ndarray:
    """对每个 t>=W: 过去 W 期内本期开出数字出现的次数。"""
    n = len(seq)
    out = np.empty(n - W)
    counts = np.bincount(seq[:W], minlength=10).astype(float)
    for i, t in enumerate(range(W, n)):
        out[i] = counts[seq[t]]
        counts[seq[t]] += 1
        counts[seq[t - W]] -= 1
    return out


def report(name: str, seq: np.ndarray) -> dict:
    x = drawn_digit_past_count(seq)
    res = {}
    for tag, xs in (("full", x), ("last1000", x[-N_TEST:])):
        m, se = xs.mean(), xs.std(ddof=1) / np.sqrt(len(xs))
        res[tag] = {"n": len(xs), "mean_count": round(float(m), 4),
                    "expected": 24.0, "z": round(float((m - 24.0) / se), 3)}
    return res


def main():
    for fname, label, npos in (("pl3_history.json", "pl3", 3),
                               ("3d_history.json", "fc3d", 3)):
        m = load(fname)
        for pos in range(npos):
            r = report(f"{label}_pos{pos + 1}", m[:, pos])
            print(f"{label} pos{pos + 1}: full mean={r['full']['mean_count']} "
                  f"z={r['full']['z']} | last1000 mean={r['last1000']['mean_count']} "
                  f"z={r['last1000']['z']}")


if __name__ == "__main__":
    main()
