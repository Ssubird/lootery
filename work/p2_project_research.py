"""P2: research ON TOP of the project's models.

A. The project's residual ML line (ExtraTrees over the four lines' ranks), walk-forward
   over the whole history instead of the last 40 draws (refit every 20 draws, repo code).
B. The lead inside the project: residual_attention_reference (neighbours +-1/+-2 of the
   fusion line's top 12) -- where does its edge come from?
     - which upstream line, which offsets, which base width
     - placebo: the same transform applied to a STALE fusion ranking (lagged 7..60 draws).
       If stale rankings do as well, the edge is not information about the next draw.
C. Project knobs re-tuned walk-forward: fusion weight, data-line windows.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(r"D:\lootery\repo\co-data-mingpan-refactor-generation-core")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, r"D:\lootery\work")
sys.stdout.reconfigure(encoding="utf-8")

import kfeat  # noqa: E402
from co_data_mingpan.config import load_config  # noqa: E402
from co_data_mingpan.fusion import residual_attention_ml as ram  # noqa: E402
from co_data_mingpan.sources.source_set import build_source_set  # noqa: E402

z = np.load(r"D:\lootery\work\project_lines.npz")
periods = [str(p) for p in z["periods"]]
actual = z["actual"]
L = {str(n): z[str(n)] for n in z["names"]}
T = len(periods)
SD5 = kfeat.null_stats(5)[1]
BAR5 = kfeat.breakeven_bar(5)[0]
ERAS = [("全部", "2020001", "2099999"), ("2021-22", "2021001", "2022999"), ("2023-24", "2023001", "2024999"),
        ("2025", "2025001", "2025999"), ("2026", "2026001", "2026999")]


def row(name, score, k=5, first=0):
    mu, sd = kfeat.null_stats(k)
    line = f"  {name:<44}"
    for _, lo, hi in ERAS:
        idx = np.array([i for i in range(first, T) if lo <= periods[i] <= hi and not np.isnan(score[i]).any()], dtype=int)
        if len(idx) < 30:
            line += f"{'-':>15}"
            continue
        h = kfeat.topk_hits(score, actual, idx, k)
        line += f"{h.mean():>8.3f}{(h.mean() - mu) / (sd / np.sqrt(len(idx))):>+6.2f} "
    print(line)


def header(title):
    print()
    print("=" * 124)
    print(title)
    print("=" * 124)
    print(f"  {'':<44}" + "".join(f"{e[0]:>15}" for e in ERAS) + f"   (选5: 随机 1.25, 打平 {BAR5:.2f})")


# ------------------------------------------------------------------ A
config = load_config(REPO / "config" / "keno8.yaml")
base = build_source_set(config)
names = ram.available_source_names(base.current, base.historical)
rows = ram.complete_period_rows(base.historical, names)
matrix = ram.build_training_matrix(rows, names)
pr = [next(iter(r.values())).period for r in rows]
ml = np.full((T, 80), np.nan)
pidx = {p: i for i, p in enumerate(periods)}
START, STEP = 400, 20
for b in range(START, len(rows), STEP):
    model = ram.fit_model(ram.matrix_prefix(matrix, b))
    for i in range(b, min(b + STEP, len(rows))):
        if pr[i] not in pidx:          # drawn after project_lines.npz was dumped
            continue
        ranked = ram.rank_numbers(model, rows[i], names)
        ml[pidx[pr[i]], np.array(ranked) - 1] = -np.arange(80)
np.save(r"D:\lootery\work\project_residual_ml.npy", ml)
header(f"A. 项目残差ML线（ExtraTrees，特征={list(names)}）全历史滚动，每 {STEP} 期重训")
for k in (3, 4, 5):
    print(f"  top-{k}:")
    row("residual_attention_line (walk-forward)", ml, k)

# ------------------------------------------------------------------ B
def spread(rank_score, width=12, base_w=0.35, w1=1.1, w2=0.45, lag=0):
    """The repo's residual transform on a ranking (rank-strength version)."""
    out = np.full((T, 80), np.nan)
    for t in range(lag, T):
        src = rank_score[t - lag]
        if np.isnan(src).any():
            continue
        order = np.argsort(-src)
        s = np.zeros(80)
        for pos, n in enumerate(order[:width]):
            strength = 80.0 - pos
            s[n] += strength * base_w
            for off, w in ((1, w1), (2, w2)):
                for c in (n - off, n + off):
                    if 0 <= c < 80:
                        s[c] += strength * w
        out[t] = s
    return out


header("B1. 线索拆解：邻号扩散（项目 residual_attention_reference 的做法）用在不同上游线上")
row("项目原线 residual_attention_reference", L["residual_attention_reference"])
for nm in ("fusion_line", "mingpan_line", "data_line"):
    row(f"邻号扩散({nm} 前12)", spread(L[nm]))
rng = np.random.default_rng(1)
row("邻号扩散(随机12个号)  [对照]", spread(rng.random((T, 80))))

header("B2. 偏移与宽度：只用本号 / 只用±1 / 只用±2；基础宽度 6/12/20（上游=融合线）")
row("只用本号 (=融合线自身)", spread(L["fusion_line"], base_w=1, w1=0, w2=0))
row("只用 ±1", spread(L["fusion_line"], base_w=0, w1=1, w2=0))
row("只用 ±2", spread(L["fusion_line"], base_w=0, w1=0, w2=1))
for w in (6, 20, 30):
    row(f"原权重，宽度 {w}", spread(L["fusion_line"], width=w))

header("B3. 安慰剂：把融合线排名推迟 N 期再做同样的邻号扩散（过期信息若同样有效，则不是对下一期的信息）")
zs = []
for lag in (0, 1, 3, 7, 15, 30, 60, 120):
    s = spread(L["fusion_line"], lag=lag)
    row(f"推迟 {lag} 期", s, first=200)
    idx = np.array([i for i in range(200, T) if not np.isnan(s[i]).any()], dtype=int)
    h = kfeat.topk_hits(s, actual, idx, 5)
    zs.append((lag, (h.mean() - 1.25) / (SD5 / np.sqrt(len(idx)))))
print("  全期 z 随推迟期数: " + "  ".join(f"lag{l}:{v:+.2f}" for l, v in zs))

# ------------------------------------------------------------------ C
header("C. 项目旋钮滚动重调：融合权重（命盘:数据，名次融合）")
def rank01(s):
    return kfeat.rank01(s)
m, d = rank01(L["mingpan_line"]), rank01(L["data_line"])
for wm in (0.0, 0.25, 0.45, 0.6, 0.75, 1.0):
    row(f"命盘 {wm:.2f} : 数据 {1 - wm:.2f}", wm * m + (1 - wm) * d)
both = [wm * m + (1 - wm) * d for wm in (0.0, 0.25, 0.45, 0.6, 0.75, 1.0)]
ok = np.array([i for i in range(T) if not np.isnan(both[0][i]).any()], dtype=int)
H = np.stack([kfeat.topk_hits(s, actual, ok, 5) for s in both])
c = np.cumsum(H, axis=1)
for W in (30, 120, 400):
    pick = np.full((T, 80), np.nan)
    for j in range(W, len(ok)):
        best = int(np.argmax(c[:, j - 1] - c[:, j - 1 - W]))
        pick[ok[j]] = both[best][ok[j]]
    row(f"每期用近 {W} 期最好的权重（阶段自适应）", pick)
