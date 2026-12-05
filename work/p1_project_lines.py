"""P1: run the PROJECT's own models and score every line over its full history.

Uses the repo code unchanged (build_runtime_source_set): mingpan_line, data_line,
fusion_line, residual_attention_reference, residual_attention_line.  Dumps each line's
full 80-number ranking per period so later research builds on the project's outputs.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(r"D:\lootery\repo\co-data-mingpan-refactor-generation-core")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, r"D:\lootery\work")
sys.stdout.reconfigure(encoding="utf-8")

import kfeat  # noqa: E402
from co_data_mingpan.config import load_config  # noqa: E402
from co_data_mingpan.fusion.source_set import build_runtime_source_set  # noqa: E402

config = load_config(REPO / "config" / "keno8.yaml")
sources = build_runtime_source_set(config)

print("== current target ==")
for s in sources.current:
    print(f"  {s.name:<30} period {s.period}  top12: {' '.join(f'{n:02d}' for n in s.top(12))}")

by_line: dict[str, dict[str, object]] = defaultdict(dict)
for s in sources.historical:
    if s.actual_numbers:
        by_line[s.name][s.period] = s
periods_all = sorted({p for d in by_line.values() for p in d}, key=int)
pidx = {p: i for i, p in enumerate(periods_all)}
T = len(periods_all)
actual = np.zeros((T, 80))
rank = {}
for name, d in by_line.items():
    r = np.full((T, 80), np.nan)
    for p, s in d.items():
        i = pidx[p]
        actual[i, np.array(sorted(s.actual_numbers)) - 1] = 1
        full = list(s.ranked_numbers)
        if len(full) < 80:
            continue
        r[i, np.array(full) - 1] = -np.arange(80)          # higher = better
    rank[name] = r
current = {}
for s in sources.current:                                  # the unsettled target period
    full = list(s.ranked_numbers)
    if len(full) == 80:
        c = np.zeros(80)
        c[np.array(full) - 1] = -np.arange(80)
        current[f"cur_{s.name}"] = c
np.savez_compressed(r"D:\lootery\work\project_lines.npz", periods=np.array(periods_all), actual=actual,
                    names=np.array(list(rank)), target=np.array(str(sources.current[0].period)), **rank, **current)

BAR = {k: kfeat.breakeven_bar(k)[0] for k in (3, 4, 5)}
ERAS = [("全部", "2020001", "2099999"), ("2021-22", "2021001", "2022999"), ("2023-24", "2023001", "2024999"),
        ("2025", "2025001", "2025999"), ("2026", "2026001", "2026999"), ("近120期", periods_all[-120], "2099999"),
        ("近40期", periods_all[-40], "2099999")]


def score(name, k, lo, hi):
    r = rank[name]
    idx = np.array([i for i, p in enumerate(periods_all) if lo <= p <= hi and not np.isnan(r[i]).any()], dtype=int)
    if len(idx) < 20:
        return None
    h = kfeat.topk_hits(r, actual, idx, k)
    mu, sd = kfeat.null_stats(k)
    return len(idx), float(h.mean()), float((h.mean() - mu) / (sd / np.sqrt(len(idx)))), (kfeat.roi(k, h) if k in kfeat.PRIZE else None), h


for k in (3, 4, 5, 12):
    mu, _ = kfeat.null_stats(k)
    print(f"\n== 项目各线 top-{k} 命中（随机 {mu:.2f}" + (f"，打平需 {BAR[k]:.3f}" if k in BAR else "") + "）: 均值 / z ==")
    print(f"  {'line':<30}" + "".join(f"{e[0]:>16}" for e in ERAS))
    for name in rank:
        line = f"  {name:<30}"
        for _, lo, hi in ERAS:
            s = score(name, k, lo, hi)
            line += f"{'-':>16}" if s is None else f"{s[1]:>9.3f}{s[2]:>+6.2f} "
        print(line)

print("\n== 实际收益（现行奖表，每期1注，全部可用期）与期数 ==")
for name in rank:
    out = []
    for k in (3, 4, 5):
        s = score(name, k, "2020001", "2099999")
        out.append(f"选{k} {s[3]:+.1%} (n={s[0]}, 全中 {int((s[4] == k).sum())} 次)")
    print(f"  {name:<30} " + "   ".join(out))
