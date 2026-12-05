"""AutoStage (v3): per-draw stage fitting with automatic strategy switching.

Every draw, a large pool of experts is re-scored on what just happened and re-weighted, so the
combination follows whatever is working in the current stage and drops it when it stops.
Nothing here uses a draw before it is drawn.

Experts
  A  every causal feature, both directions (hot AND cold, chase AND fade)
  B  stage ridge: a model re-fitted before EVERY draw on only the last 15..240 draws
     (test-time adaptation; closed form via cumulative Gram matrices)
  C  per-draw online logistic models at three learning rates
  D  effectiveness-trend: weight each feature by how well it did over the last W draws,
     and the reverse (fade what just worked)
  E  the trained v2 models (trees, networks) and the project's own lines
Meta layer (per objective: AUC, top-3, top-4, top-6, top-10 hits)
  Fixed-Share / tracking the best expert (Herbster & Warmuth), sliding-window top-m,
  discounted leaders — 27 configurations
Top layer
  Fixed-Share over the 27 configurations, so no setting is hand-picked.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import engine
import kfeat
import kfeat2

WORK = Path(r"D:\lootery\work")
START = engine.WF_START
OBJ = {"auc": None, "h3": 3, "h4": 4, "h6": 6, "h10": 10}
RIDGE_W, RIDGE_LAM = (15, 30, 60, 120, 240), (0.3, 3.0)
TREND_W = (10, 30, 60, 120, 365)
FS = [(eta, a) for eta in (0.05, 0.2, 0.8) for a in (0.0, 0.01, 0.1)]
SW = [(W, m) for W in (10, 30, 60, 120, 365) for m in (1, 5, 20)]
DISC = (0.9, 0.97, 0.99)


def rank_rows(S, seed: int = 0) -> np.ndarray:
    """Per-draw ranks scaled to 0..1 (1 = best); rows containing NaN become 0.5."""
    S = np.asarray(S, dtype=np.float64)
    bad = np.isnan(S).any(-1)
    S = np.where(bad[..., None], 0.0, S)
    S = S + np.random.default_rng(seed).random(S.shape) * 1e-7 * (S.std(-1, keepdims=True) + 1e-12)
    r = (np.argsort(np.argsort(S, axis=-1), axis=-1) / 79.0).astype(np.float32)
    r[bad] = 0.5
    return r


def gains(R: np.ndarray, mat: np.ndarray) -> dict[str, np.ndarray]:
    """Standardised per-draw gain of every expert for every objective, shape (E, T)."""
    T = len(mat)
    r, m = R[:, :T], mat.astype(np.float32)[None]
    out = {"auc": ((((r * 79 + 1) * m).sum(2) - 210) / 1200 - 0.5) / kfeat2.AUC_SD}
    for name, k in OBJ.items():
        if k:
            out[name] = (((r > (79.5 - k) / 79) * m).sum(2) - k / 4) / kfeat.null_stats(k)[1]
    for g in out.values():
        g[:, :START] = 0.0
    return out


def stage_ridge(X: np.ndarray, mat: np.ndarray) -> dict[str, np.ndarray]:
    T, d = len(mat), X.shape[2]
    ref = X[engine.MIN_ROW:START].reshape(-1, d)
    Z = np.clip((X - ref.mean(0)) / (ref.std(0) + 1e-6), -8.0, 8.0).astype(np.float64)
    G, b = np.zeros((T + 1, d, d)), np.zeros((T + 1, d))
    G[1:] = np.cumsum(Z[:T].transpose(0, 2, 1) @ Z[:T], axis=0)
    b[1:] = np.cumsum(np.einsum("tni,tn->ti", Z[:T], mat - 0.25), axis=0)
    rows = np.arange(START, T + 1)
    out = {}
    for W in RIDGE_W:
        A, rhs = G[rows] - G[rows - W], b[rows] - b[rows - W]
        for lam in RIDGE_LAM:
            w = np.linalg.solve(A + lam * W * 80 * np.eye(d), rhs[..., None])[..., 0]
            S = np.full((T + 1, 80), np.nan)
            S[rows] = np.einsum("tnd,td->tn", Z[rows], w)
            out[f"阶段岭回归 近{W}期 λ{lam}"] = S
    return out


FAMILIES = {
    "短期热度": ("freq3", "freq5", "freq10", "ewma3", "ewma10", "hit_lag1", "hit_lag2", "hit_lag3", "streak", "近24期线性加权"),
    "中期热度": ("freq20", "freq30", "freq50", "ewma30", "近30期频率", "近60期频率"),
    "长期热度": ("freq100", "freq200", "freq_all", "近120期频率", "近240期频率", "freq365", "freq730"),
    "遗漏": ("gap", "gap_prev", "gap_mean5", "gap_minus_mean5"),
    "邻号形态": ("nb1_last", "nb2_last", "tail_last", "decade_last", "tail_5", "decade_5", "pair_follow"),
    "出球顺序": ("order_last_draw", "order_last_hit", "order_mean5", "early_exit30", "late_exit30"),
    "命盘": ("同日干", "同日支", "同时干", "同日四化", "同时四化", "同日柱", "同月柱", "同月支"),
    "日历": ("同星期几", "同日号", "同月份"),
    "彩民人气": ("crowd_pop_all", "crowd_pop_300"),
    "双色球联动": ("ssq_red_last", "ssq_blue_last", "ssq_red_5"),
}


def bank(X: np.ndarray, names: list[str], mat: np.ndarray, extra: dict | None = None, pool: str = "all"):
    """Returns (labels, R float32 (E, T+1, 80)).

    pool = "all": every single feature in both directions plus the fitted experts;
    pool = "families": features are first pooled into ten families (fewer arms, so the
    re-weighting needs fewer draws to tell which one is working)."""
    T = len(mat)
    keep = [j for j, n in enumerate(names) if not n.startswith("ctx_") and n != "weekday"]
    feats = rank_rows(np.transpose(X[:, :, keep], (2, 0, 1)), seed=1)
    kept = [names[j] for j in keep]
    if pool == "families":
        labels, parts = [], []
        for fam, members in FAMILIES.items():
            rows = [kept.index(m) for m in members if m in kept]
            if rows:
                r = rank_rows(feats[rows].mean(0), seed=7)
                labels += [f"族:追{fam}", f"族:反{fam}"]
                parts += [r[None], (1.0 - r)[None]]
    else:
        labels = [f"+{n}" for n in kept] + [f"-{n}" for n in kept]
        parts = [feats, 1.0 - feats]
    for name, S in stage_ridge(X, mat).items():
        labels.append(name)
        parts.append(rank_rows(S, seed=2)[None])
    for lr in (0.002, 0.02, 0.1):
        labels.append(f"逐期在线模型 lr{lr}")
        parts.append(rank_rows(engine.online_logit(X, mat, lr), seed=3)[None])
    g = gains(feats, mat)["auc"].astype(np.float64)
    cum = np.concatenate([np.zeros((len(keep), 1)), np.cumsum(g, axis=1)], axis=1)
    t = np.arange(T + 1)
    for W in TREND_W:
        eff = cum[:, t] - cum[:, np.maximum(START, t - W)]
        S = np.einsum("ft,ftn->tn", eff, feats - 0.5)
        S[:START + 1] = np.nan
        r = rank_rows(S, seed=4)
        labels += [f"顺势: 近{W}期有效的特征", f"逆势: 近{W}期有效的特征反着用"]
        parts += [r[None], (1.0 - r)[None]]
        parts[-1][0][np.isnan(S).any(1)] = 0.5
    for name, S in (extra or {}).items():
        labels.append(name)
        parts.append(rank_rows(S, seed=5)[None])
    R = np.concatenate(parts, axis=0)
    R[:, :START] = 0.5
    return labels, R


def meta(R: np.ndarray, G: np.ndarray):
    """27 re-weighting configurations. Returns (scores (C, T+1, 80), labels, weights used for the next draw (C, E))."""
    E, T = G.shape
    cum = np.concatenate([np.zeros((E, 1)), np.cumsum(G, axis=1)], axis=1)
    labels = [f"FixedShare η{e} α{a}" for e, a in FS] + [f"近{W}期前{m}名" for W, m in SW] + [f"折扣领先 γ{g}" for g in DISC]
    C, nf, ns = len(labels), len(FS), len(SW)
    out = np.full((C, T + 1, 80), np.nan, dtype=np.float32)
    wfs, disc, gam = np.full((nf, E), 1.0 / E), np.zeros((len(DISC), E)), np.array(DISC)[:, None]
    Wm = np.zeros((C, E))
    for t in range(START, T + 1):
        Wm[:] = 0.0
        Wm[:nf] = wfs
        for i, (W, m) in enumerate(SW):
            trail = cum[:, t] - cum[:, max(START, t - W)]
            Wm[nf + i, np.argpartition(-trail, m - 1)[:m]] = 1.0 / m
        for i in range(len(DISC)):
            Wm[nf + ns + i, np.argpartition(-disc[i], 4)[:5]] = 0.2
        out[:, t] = Wm @ R[:, t]
        if t < T:
            g = G[:, t]
            for i, (eta, a) in enumerate(FS):
                w = wfs[i] * np.exp(eta * (g - g.max()))
                wfs[i] = (1 - a) * w / w.sum() + a / E
            disc = disc * gam + g
    return out, labels, Wm.copy()


def top_layer(Rc: np.ndarray, Gc: np.ndarray, eta: float = 0.2, alpha: float = 0.02):
    C, T = Gc.shape
    w = np.full(C, 1.0 / C)
    out = np.full((T + 1, 80), np.nan)
    for t in range(START, T + 1):
        out[t] = w @ Rc[:, t]
        if t < T:
            g = Gc[:, t]
            w = w * np.exp(eta * (g - g.max()))
            w = (1 - alpha) * w / w.sum() + alpha / C
    return out, w


def run(R: np.ndarray, mat: np.ndarray, objectives=tuple(OBJ)):
    """Final score per objective, plus (config labels, config weights, expert weights) for the next draw."""
    G = gains(R, mat)
    finals, state = {}, {}
    for obj in objectives:
        S, labels, Wlast = meta(R, G[obj])
        Rc = rank_rows(S, seed=6)
        Rc[:, :START] = 0.5
        final, w = top_layer(Rc, gains(Rc, mat)[obj])
        finals[obj] = final
        state[obj] = (labels, w, w @ Wlast)
    return finals, state


def load_base_preds(D: dict) -> dict[str, np.ndarray]:
    """Scores of the trained v2 models and the project's lines, aligned to D (row T = next draw)."""
    mat, periods, target = D["mat"], D["periods"], D["target"]
    T = len(mat)
    P: dict[str, np.ndarray] = {}
    for f in ("preds_t1.npz", "preds_t2a.npz", "preds_t2b.npz"):
        z = np.load(WORK / f)
        for n in z["names"]:
            s = z[str(n)]
            if s.shape[0] != T + 1:
                raise SystemExit(f"{f} was trained on {s.shape[0] - 1} draws but the data has {T}; retrain")
            P[str(n)] = s
    z = np.load(WORK / "project_lines.npz")
    if str(z["target"]) != target:
        raise SystemExit(f"project lines are for {z['target']}, data target is {target}; run p1_project_lines.py")
    row = {str(p): i for i, p in enumerate(z["periods"])}
    for line in ("mingpan_line", "data_line", "fusion_line", "residual_attention_reference"):
        s = np.full((T + 1, 80), np.nan)
        for t, p in enumerate(periods):
            if p in row:
                s[t] = z[line][row[p]]
        s[T] = z[f"cur_{line}"]
        P[f"项目:{line}"] = s
    return P


def feature_only_stats(D: dict, mat=None, pos=None, pool: str = "all") -> dict[str, float]:
    """The pipeline with experts A-D only (computable on simulated draws), scored on the last
    year of draws — the statistic used to compare real data with fair-draw histories."""
    mat = D["mat"] if mat is None else mat
    X, names, _, _ = kfeat2.build(D, mat=mat, pos=pos, external=False)
    _, R = bank(X, names, mat, pool=pool)
    finals, _ = run(R, mat, objectives=("auc", "h6"))
    idx = np.array([i for i, p in enumerate(D["periods"]) if p >= kfeat.HOLDOUT_FIRST_PERIOD])
    h6 = kfeat.topk_hits(finals["h6"], mat, idx, 6)
    return {"auc_z": kfeat2.auc_z(kfeat2.auc_per_draw(finals["auc"], mat, idx))[1], "h6": float(h6.mean()),
            "h6_last60": float(h6[-60:].mean()), "auc_z_last60": kfeat2.auc_z(kfeat2.auc_per_draw(finals["auc"], mat, idx[-60:]))[1]}
