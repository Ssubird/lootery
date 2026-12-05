"""U2: AutoStage report for the plays actually used — 选5 六码复式, 选4, 选3, 选10 — with
tonight's tickets and the forward ledger.

Each play uses the combination tuned to ITS OWN target (top-6 / top-4 / top-3 / top-10 hits).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from math import comb

import numpy as np

import autostage as au
import kfeat
import kfeat2

sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time()
LEDGER = au.WORK / "ledger_v2.jsonl"
PRIZE = {**kfeat.PRIZE, 10: {10: 5_000_000, 9: 8000, 8: 720, 7: 80, 6: 5, 5: 3, 0: 2}}
PLAYS = [("选5 六码复式", "h6", 5, 6), ("选4 单注", "h4", 4, 4), ("选3 单注", "h3", 3, 3), ("选10 单注", "h10", 10, 10)]

D = kfeat2.load()
mat, periods, target = D["mat"], D["periods"], D["target"]
T = len(mat)
X, names, groups, _ = kfeat2.build(D)
labels, R = au.bank(X, names, mat, extra=au.load_base_preds(D))
finals, state = au.run(R, mat)
print(f"draws {T} (..{periods[-1]}), target {target}; experts {len(labels)}, re-weighting configurations {len(au.FS) + len(au.SW) + len(au.DISC)}; {time.time() - t0:.0f}s")

cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])
behind = np.full((T + 1, 80), np.nan)
behind[365:] = -(cs[365:] - cs[:-365])
fusion = R[labels.index("项目:fusion_line")]
SOURCES = {"AutoStage": None, "落后365期": behind, "项目融合线": fusion}


def seg(lo: str, hi: str) -> np.ndarray:
    return np.array([i for i in range(au.START + 60, T) if lo <= periods[i] <= hi])


y26 = seg("2026001", "2026999")
q = np.array_split(y26, 4)
SEGS = [("2024", seg("2024001", "2024999")), ("2025", seg("2025001", "2025999")), ("2026", y26)] + \
       [(f"2026 第{i + 1}季", s) for i, s in enumerate(q)] + [("近60期", y26[-60:]), ("近30期", y26[-30:])]


def play(score: np.ndarray, idx: np.ndarray, k: int, cover: int):
    s = score[idx] + np.random.default_rng(0).random((len(idx), 80)) * 1e-9
    hits = np.take_along_axis(mat[idx], np.argsort(-s, axis=1)[:, :cover], axis=1).sum(1).astype(int)
    pay = np.array([sum(comb(h, j) * comb(cover - h, k - j) * PRIZE[k].get(j, 0) for j in range(k + 1) if k - j <= cover - h) for h in hits])
    return hits, float(pay.sum() / (2 * comb(cover, k) * len(idx)))


for name, obj, k, cover in PLAYS:
    print()
    print("=" * 118)
    print(f"{name}   每期 {2 * comb(cover, k)} 元；平均命中的随机水平 {cover / 4:.2f}；随机票返还约 57%")
    print("=" * 118)
    print(f"  {'阶段':<12}{'期数':>5} | " + " | ".join(f"{s + ' 命中':>14}{'返还':>8}{'最好':>5}" for s in SOURCES))
    for label, idx in SEGS:
        line = f"  {label:<12}{len(idx):>5} | "
        cells = []
        for sname, score in SOURCES.items():
            hits, ret = play(finals[obj] if score is None else score, idx, k, cover)
            cells.append(f"{hits.mean():>16.3f}{ret:>10.0%}{hits.max():>6}")
        print(line + " | ".join(cells))

print()
print("=" * 118)
print("本阶段正在用什么（下一期的权重最大的专家，选5 六码目标）")
print("=" * 118)
cfg_labels, cfg_w, exp_w = state["h6"]
print("  调权方式: " + "，".join(f"{cfg_labels[i]} {cfg_w[i]:.0%}" for i in np.argsort(-cfg_w)[:4]))
print("  专家: " + "；".join(f"{labels[i]} {exp_w[i]:.1%}" for i in np.argsort(-exp_w)[:8]))

picks = {name: [int(v) for v in np.argsort(-finals[obj][T], kind="stable")[:cover] + 1] for name, obj, k, cover in PLAYS}
entries = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines()] if LEDGER.exists() else []
if not any(e["target"] == target and e.get("track") == "autostage" for e in entries):
    entries.append({"target": target, "track": "autostage", "model": "autostage_v3", "written": dt.datetime.now().isoformat(timespec="seconds"),
                    "top10": picks["选10 单注"], "plays": picks})
    LEDGER.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
drawn = {p: set(np.flatnonzero(mat[i]) + 1) for i, p in enumerate(periods)}
mine = [e for e in entries if e.get("track") == "autostage"]
settled = [e for e in mine if e["target"] in drawn]
print()
print("=" * 118)
print("前瞻账本（开奖前写下，开奖后结算）")
print("=" * 118)
total_cost = total_pay = 0.0
for e in settled[-10:]:
    cells = []
    for name, obj, k, cover in PLAYS:
        h = len(set(e["plays"][name]) & drawn[e["target"]])
        cells.append(f"{name} 中{h}")
    print(f"  {e['target']}  " + "  ".join(cells))
for e in settled:
    for name, obj, k, cover in PLAYS:
        h = len(set(e["plays"][name]) & drawn[e["target"]])
        total_cost += 2 * comb(cover, k)
        total_pay += sum(comb(h, j) * comb(cover - h, k - j) * PRIZE[k].get(j, 0) for j in range(k + 1) if k - j <= cover - h)
if settled:
    print(f"  已结算 {len(settled)} 期，四种玩法合计投入 {total_cost:.0f} 元，返还 {total_pay:.0f} 元（{total_pay / total_cost:.0%}）")
else:
    print("  还没有已结算的期数。")
mine_now = next(e for e in mine if e["target"] == target)
print(f"\n  第 {target} 期（账本内写入时间 {mine_now['written']}）")
for name, obj, k, cover in PLAYS:
    print(f"    {name:<10} {' '.join(f'{v:02d}' for v in sorted(mine_now['plays'][name]))}")
print(f"\ntotal {time.time() - t0:.0f}s")
