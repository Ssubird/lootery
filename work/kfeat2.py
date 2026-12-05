"""Composite model v2 — the full causal feature bank and shared evaluation helpers.

Row t of every array describes the state BEFORE draw t; row T is the next, unseen draw.

Feature groups (all per number, shape (T+1, 80, d)):
  base     46  history, gaps, streaks, exit ORDER, geometry of the last draw (kfeat)
  mingpan   8  the project's 命盘 blocks + 日柱(六十甲子) + 月柱: rate among prior draws
               sharing today's value
  calendar  3  same weekday / day of month / month
  window    5  the project's 数据线 blocks (window frequency, 24-draw linear momentum)
  long      2  frequency over the last 365 / 730 draws (the 回归 lead)
  crowd     2  how popular each number is with PLAYERS, estimated from winner counts
  ssq       3  numbers of the latest 双色球 draws before this draw
Context tokens (per draw, multi-hot) feed the embedding network: 日干 日支 月支 星期 四化星.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np

import kfeat
import projfeat
from common import load_kl8, load_ssq

STEMS, BRANCHES = "甲乙丙丁戊己庚辛壬癸", "子丑寅卯辰巳午未申酉戌亥"
STARS = ("右弼", "天同", "天机", "天梁", "太阳", "太阴", "左辅", "巨门", "廉贞", "文昌", "文曲", "武曲", "破军", "紫微", "贪狼")
AUC_SD = float(np.sqrt(81 / (12 * 20 * 60)))          # sd of one draw's AUC when the ranking is uninformative


def load() -> dict:
    """Draws (with exit order) aligned with the project's 命盘 rows, plus the target row."""
    periods, dates, mat, pos, wd = kfeat.load()
    rows = json.loads((projfeat.REPO / "data" / "predict" / "keno8_predict_data.json").read_text(encoding="utf-8"))
    rows.sort(key=lambda r: int(r["period"]))
    by_period = {str(r["period"]): r for r in rows}
    missing = [p for p in periods if p not in by_period]
    if missing:
        raise SystemExit(f"project predict data lacks {len(missing)} drawn periods (e.g. {missing[-1]}); refresh the project first")
    later = [r for r in rows if int(r["period"]) > int(periods[-1])]
    if not later:
        raise SystemExit("project predict data has no target row after the last draw; refresh the project first")
    target = later[0]
    chart = [by_period[p] for p in periods] + [target]
    all_dates = dates + [dt.date.fromisoformat(target["date"])]
    return {"periods": periods, "dates": all_dates, "mat": mat, "pos": pos, "wd": wd, "chart": chart, "target": str(target["period"])}


def _rates(mat_ext: np.ndarray, keys: list[list]) -> np.ndarray:
    return projfeat._conditional_rates(mat_ext, keys)


def _crowd(periods: list[str], mat: np.ndarray) -> dict[str, np.ndarray]:
    """Per-number popularity with players.  For each past draw, how many winners the low tiers
    had relative to sales (vs the trailing 60-draw norm) says how popular THAT draw's numbers
    were; a number's popularity is the gap between draws with and without it."""
    T = len(periods)
    tiers = {r["period"]: r for r in load_kl8() if r["tiers"]}
    z = np.full(T, np.nan)
    logs = {key: np.full(T, np.nan) for key in ((2, 2), (3, 2), (5, 3), (6, 3), (10, 5))}
    for i, p in enumerate(periods):
        r = tiers.get(p)
        if r and r["sales"] > 0:
            for key in logs:
                if r["tiers"][key][0] > 0:
                    logs[key][i] = np.log(r["tiers"][key][0] / r["sales"])
    norm = []
    for key, v in logs.items():
        base = np.array([np.nanmedian(v[max(0, i - 60):i]) if i >= 20 else np.nan for i in range(T)])
        norm.append(v - base)
    stack = np.array(norm)
    seen = ~np.isnan(stack).all(axis=0)
    z = np.full(T, np.nan)
    z[seen] = np.nanmean(stack[:, seen], axis=0)
    out = {}
    for name, window in (("crowd_pop_all", None), ("crowd_pop_300", 300)):
        f = np.zeros((T + 1, 80))
        ok = ~np.isnan(z)
        zi = np.where(ok, z, 0.0)
        s_in = np.vstack([np.zeros((1, 80)), np.cumsum(mat * zi[:, None], 0)])
        c_in = np.vstack([np.zeros((1, 80)), np.cumsum(mat * ok[:, None], 0)])
        s_all = np.concatenate([[0.0], np.cumsum(zi)])
        c_all = np.concatenate([[0.0], np.cumsum(ok)])
        for t in range(1, T + 1):
            a = 0 if window is None else max(0, t - window)
            si, ci = s_in[t] - s_in[a], c_in[t] - c_in[a]
            so, co = (s_all[t] - s_all[a]) - si, (c_all[t] - c_all[a]) - ci
            f[t] = si / (ci + 10.0) - so / (co + 10.0)
        out[name] = f
    return out


def _ssq(dates: list) -> dict[str, np.ndarray]:
    ssq = [(dt.date.fromisoformat(r["date"]), r["reds"], r["blue"]) for r in load_ssq()]
    red_last, blue_last, red_5 = (np.zeros((len(dates), 80)) for _ in range(3))
    j = 0
    for t, d in enumerate(dates):
        while j < len(ssq) and ssq[j][0] < d:
            j += 1
        if j == 0:
            continue
        red_last[t, np.array(ssq[j - 1][1]) - 1] = 1
        blue_last[t, ssq[j - 1][2] - 1] = 1
        for _, reds, _ in ssq[max(0, j - 5):j]:
            red_5[t, np.array(reds) - 1] += 0.2
    return {"ssq_red_last": red_last, "ssq_blue_last": blue_last, "ssq_red_5": red_5}


def build(data: dict, *, mat=None, pos=None, external: bool = True):
    """Returns (X float32 (T+1,80,d), names, groups {group: [column indices]}, tokens (T+1, n_tokens)).

    Pass mat/pos to build on simulated draws; external=False drops the crowd group (it needs
    the real winner counts)."""
    mat = data["mat"] if mat is None else mat
    pos = data["pos"] if pos is None else pos
    T = len(mat)
    chart, dates = data["chart"], data["dates"]
    base, base_names = kfeat.build(mat, pos, data["wd"])
    mat_ext = np.vstack([mat, np.zeros((1, 80))])
    groups: dict[str, dict[str, np.ndarray]] = {"base": {n: base[:, :, j] for j, n in enumerate(base_names)}}
    pillar = [r["chineseDate"].split() for r in chart]
    groups["mingpan"] = {
        "同日干": _rates(mat_ext, [[r["daily_energy"]["stem"]] for r in chart]),
        "同日支": _rates(mat_ext, [[r["daily_energy"]["branch"]] for r in chart]),
        "同时干": _rates(mat_ext, [[r["hourly_energy"]["stem"]] for r in chart]),
        "同日四化": _rates(mat_ext, [sorted(set(r["daily_energy"].get("mutagen") or [])) for r in chart]),
        "同时四化": _rates(mat_ext, [sorted(set(r["hourly_energy"].get("mutagen") or [])) for r in chart]),
        "同日柱": _rates(mat_ext, [[p[2]] for p in pillar]),
        "同月柱": _rates(mat_ext, [[p[1]] for p in pillar]),
        "同月支": _rates(mat_ext, [[p[1][1]] for p in pillar]),
    }
    groups["calendar"] = {
        "同星期几": _rates(mat_ext, [[d.weekday()] for d in dates]),
        "同日号": _rates(mat_ext, [[d.day] for d in dates]),
        "同月份": _rates(mat_ext, [[d.month] for d in dates]),
    }
    groups["window"] = projfeat.frequency_components(mat_ext)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, 0)])
    long = {}
    for L in (365, 730):
        f = np.full((T + 1, 80), 0.25)
        f[L:] = (cs[L:] - cs[:-L]) / L
        long[f"freq{L}"] = f
    groups["long"] = long
    if external:
        groups["crowd"] = _crowd(data["periods"], mat)
    groups["ssq"] = _ssq(dates)
    names, cols, index = [], [], {}
    for g, feats in groups.items():
        index[g] = list(range(len(names), len(names) + len(feats)))
        names += list(feats)
        cols += list(feats.values())
    X = np.stack(cols, axis=2).astype(np.float32)
    if np.isnan(X).any():
        raise ValueError("NaN in features")
    tok = np.zeros((T + 1, 10 + 12 + 12 + 7 + len(STARS)), dtype=np.float32)
    for t, (r, p, d) in enumerate(zip(chart, pillar, dates)):
        tok[t, STEMS.index(p[2][0])] = 1
        tok[t, 10 + BRANCHES.index(p[2][1])] = 1
        tok[t, 22 + BRANCHES.index(p[1][1])] = 1
        tok[t, 34 + d.weekday()] = 1
        for star in r["daily_energy"].get("mutagen") or []:
            tok[t, 41 + STARS.index(star)] = 1
    return X, names, index, tok


def auc_per_draw(score: np.ndarray, mat: np.ndarray, idx: np.ndarray, seed: int = 0) -> np.ndarray:
    """AUC of the ranking against each draw's 20 numbers (0.5 = uninformative). Uses all 80
    numbers, so it is far more sensitive than counting hits of a top-5."""
    s = score[idx] + np.random.default_rng(seed).random((len(idx), 80)) * 1e-9
    ranks = np.argsort(np.argsort(s, axis=1), axis=1) + 1.0
    return ((ranks * mat[idx]).sum(1) - 20 * 21 / 2) / (20 * 60)


def auc_z(auc: np.ndarray) -> tuple[float, float]:
    return float(auc.mean()), float((auc.mean() - 0.5) / (AUC_SD / np.sqrt(len(auc))))


def fair_draws(T: int, seed: int):
    order = np.argsort(np.random.default_rng(seed).random((T, 80)), axis=1)[:, :20]
    mat, pos = np.zeros((T, 80)), np.zeros((T, 80))
    for k in range(20):
        mat[np.arange(T), order[:, k]] = 1
        pos[np.arange(T), order[:, k]] = k + 1
    return mat, pos
