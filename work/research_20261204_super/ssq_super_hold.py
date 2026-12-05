"""Upgraded SSQ Causal Monthly Hold & Super-Crowding Model (Pairwise Red Co-Popularity + Robust/Stacked Regressors).

Evaluates strictly causal pre-2025 fit (with time-ordered validation) on 2025 and 2026 out-of-sample draws:
1. Baseline 49-feature Ridge (`ridge_49`, from prior round)
2. Extended 65-feature Pairwise Co-Popularity + Birthday/Arithmetic-Progression/Zone-Entropy Ridge (`ridge_65_pair`)
3. Robust Huber Regressor on 65 features (`huber_65`)
4. Gradient Boosted Huber/Poisson Tree (`hgbr_65`)
5. Stacked Super-Crowding Ensemble (`super_crowd_stack`: time-validated convex blend of Ridge-65 + Huber-65 + HGBR-65)
Also generates causal monthly 6-red + 10-blue (20 yuan promo-qualifying) tickets for the current December 2026 window!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import ssqcrowd as sc  # noqa: E402


def build_pairwise_co_pop(hist: sc.History) -> tuple[np.ndarray, list[np.ndarray]]:
    """Causally accumulate pairwise red-ball player crowding log-excess before each draw t!
    When a winning 6-red draw has high crowding z_s = log(crowd_s), all C(6,2)=15 pairs in that draw
    accumulate crowd weight; shrinking toward 0 yields a strictly causal 33x33 co-popularity matrix!"""
    n = len(hist.rows)
    S_pair = np.zeros((33, 33), dtype=np.float64)
    C_pair = np.zeros((33, 33), dtype=np.float64)
    S_all = 0.0
    C_all = 0.0

    # Store causal extra 16 features for any candidate combo at time t via state_ext(t)
    states = []
    for t, r in enumerate(hist.rows):
        mean_all = S_all / max(C_all, 1.0)
        pair_mat = (S_pair - C_pair * mean_all) / (C_pair + 8.0)
        np.fill_diagonal(pair_mat, 0.0)
        states.append(pair_mat.copy())
        if r["sales"] > 0 and r["tiers"][1][0] > 0:
            z = math.log(sc.crowd(r))
            idx = np.asarray(r["reds"], dtype=np.int64) - 1
            S_pair[np.ix_(idx, idx)] += z
            C_pair[np.ix_(idx, idx)] += 1.0
            S_all += z
            C_all += 1.0
    mean_all = S_all / max(C_all, 1.0)
    final_mat = (S_pair - C_pair * mean_all) / (C_pair + 8.0)
    np.fill_diagonal(final_mat, 0.0)
    states.append(final_mat)
    return np.array([]), states


def super_features(combos: np.ndarray, base_state: dict[str, np.ndarray], pair_mat: np.ndarray) -> np.ndarray:
    """49 base features + 16 higher-order human conscious-selection & pairwise co-popularity features = 65 features."""
    X49 = sc.features(combos, base_state)
    v = np.asarray(combos, dtype=np.int64)
    n = len(v)
    extra = np.zeros((n, 16), dtype=np.float64)
    tri_a, tri_b = np.triu_indices(6, 1)
    vi = v - 1
    pair_vals = pair_mat[vi[:, tri_a], vi[:, tri_b]]  # (n, 15)

    # 0..2: pairwise co-popularity sum, max, min
    extra[:, 0] = pair_vals.sum(axis=1)
    extra[:, 1] = pair_vals.max(axis=1)
    extra[:, 2] = pair_vals.min(axis=1)
    # 3..5: birthday / lucky-number concentration
    extra[:, 3] = ((v >= 1) & (v <= 12)).sum(axis=1) ** 2 / 36.0      # month-heavy quadratic
    extra[:, 4] = np.isin(v, [6, 8, 9, 16, 18, 19, 26, 28, 29]).sum(axis=1)  # lucky 6/8/9 tails
    extra[:, 5] = np.isin(v, [4, 14, 24]).sum(axis=1)                        # avoided '4' tails
    # 6..8: arithmetic progression & symmetric spacing patterns
    d = np.diff(v, axis=1)
    extra[:, 6] = (np.diff(d, axis=1) == 0).sum(axis=1)               # 3-term consecutive equal step (e.g. 05-10-15)
    extra[:, 7] = d.std(axis=1)                                       # spacing regularity
    extra[:, 8] = v.sum(axis=1) / 102.0                               # sum normalized around 102
    # 9..11: 3-zone balance (1..11, 12..22, 23..33)
    z1 = (v <= 11).sum(axis=1)
    z2 = ((v >= 12) & (v <= 22)).sum(axis=1)
    z3 = (v >= 23).sum(axis=1)
    extra[:, 9] = ((z1 == 2) & (z2 == 2) & (z3 == 2)).astype(float)   # textbook 2-2-2 balanced ticket
    extra[:, 10] = np.maximum(np.maximum(z1, z2), z3)                 # zone concentration
    extra[:, 11] = (v[:, 0] == 1).astype(float) + (v[:, 5] == 33).astype(float)  # edge anchors 01 & 33
    # 12..15: non-linear recency & omission interactions
    g = base_state["gap"][vi]
    extra[:, 12] = np.log1p(g).mean(axis=1)
    extra[:, 13] = (g == 0).sum(axis=1) * (d == 1).sum(axis=1)
    extra[:, 14] = (base_state["hot30"][vi] >= 8).sum(axis=1)
    extra[:, 15] = (g >= 15).sum(axis=1)
    return np.concatenate([X49, extra], axis=1)


def fit_and_eval() -> None:
    hist = sc.History()
    _, pair_states = build_pairwise_co_pop(hist)
    X49, X65, y, per, idx = [], [], [], [], []
    for t, r in enumerate(hist.rows):
        if r["period"] >= "2014001" and r["sales"] > 0 and r["tiers"][1][0] > 0:
            st = hist.state(t)
            c = np.array([r["reds"]])
            X49.append(sc.features(c, st)[0])
            X65.append(super_features(c, st, pair_states[t])[0])
            y.append(math.log(sc.crowd(r)))
            per.append(r["period"])
            idx.append(t)
    X49, X65, y, per, idx = map(np.asarray, (X49, X65, y, per, idx))

    tr = np.flatnonzero(per < "2025001")
    cut = int(len(tr) * 0.8)
    f_idx, v_idx = tr[:cut], tr[cut:]

    def std_stats(A):
        mu, sd = A.mean(0), A.std(0)
        sd[sd < 1e-8] = 1.0
        return mu, sd

    mu49, sd49 = std_stats(X49[f_idx])
    mu65, sd65 = std_stats(X65[f_idx])

    # 1. Tune Ridge-49
    best_l49 = max([10.0, 30.0, 100.0, 300.0, 600.0], key=lambda l: spearmanr(
        Ridge(alpha=l).fit((X49[f_idx] - mu49) / sd49, y[f_idx]).predict((X49[v_idx] - mu49) / sd49), y[v_idx]
    ).statistic)
    # 2. Tune Ridge-65
    best_l65 = max([10.0, 30.0, 100.0, 300.0, 600.0, 1000.0], key=lambda l: spearmanr(
        Ridge(alpha=l).fit((X65[f_idx] - mu65) / sd65, y[f_idx]).predict((X65[v_idx] - mu65) / sd65), y[v_idx]
    ).statistic)
    # 3. Tune Huber-65
    best_hub = max([1.0, 10.0, 50.0, 150.0], key=lambda a: spearmanr(
        HuberRegressor(alpha=a, max_iter=500).fit((X65[f_idx] - mu65) / sd65, y[f_idx]).predict((X65[v_idx] - mu65) / sd65), y[v_idx]
    ).statistic)
    # 4. Tune HGBR-65
    best_hgb = max([10.0, 50.0, 150.0], key=lambda l2: spearmanr(
        HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, min_samples_leaf=80, l2_regularization=l2, random_state=42)
        .fit((X65[f_idx] - mu65) / sd65, y[f_idx]).predict((X65[v_idx] - mu65) / sd65), y[v_idx]
    ).statistic)

    # Validation predictions for stacking weights (strictly pre-2025!)
    val_preds = np.column_stack([
        Ridge(alpha=best_l65).fit((X65[f_idx] - mu65) / sd65, y[f_idx]).predict((X65[v_idx] - mu65) / sd65),
        HuberRegressor(alpha=best_hub, max_iter=500).fit((X65[f_idx] - mu65) / sd65, y[f_idx]).predict((X65[v_idx] - mu65) / sd65),
        HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, min_samples_leaf=80, l2_regularization=best_hgb, random_state=42)
        .fit((X65[f_idx] - mu65) / sd65, y[f_idx]).predict((X65[v_idx] - mu65) / sd65),
    ])
    res_w = minimize(
        lambda w: float(np.mean((val_preds @ w - y[v_idx]) ** 2)),
        x0=np.array([0.5, 0.3, 0.2]),
        bounds=[(0.0, 1.0)] * 3,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
    )
    stack_w = res_w.x

    # Refit on full pre-2025 training set
    mu49_f, sd49_f = std_stats(X49[tr])
    mu65_f, sd65_f = std_stats(X65[tr])
    m_r49 = Ridge(alpha=best_l49).fit((X49[tr] - mu49_f) / sd49_f, y[tr])
    m_r65 = Ridge(alpha=best_l65).fit((X65[tr] - mu65_f) / sd65_f, y[tr])
    m_hub = HuberRegressor(alpha=best_hub, max_iter=500).fit((X65[tr] - mu65_f) / sd65_f, y[tr])
    m_hgb = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, min_samples_leaf=80, l2_regularization=best_hgb, random_state=42).fit((X65[tr] - mu65_f) / sd65_f, y[tr])

    def pred_all(kind: str, c49: np.ndarray, c65: np.ndarray) -> np.ndarray:
        z49 = np.clip((c49 - mu49_f) / sd49_f, -10, 10)
        z65 = np.clip((c65 - mu65_f) / sd65_f, -10, 10)
        if kind == "ridge_49_baseline":
            return m_r49.predict(z49)
        if kind == "ridge_65_pairwise":
            return m_r65.predict(z65)
        if kind == "huber_65_robust":
            return m_hub.predict(z65)
        if kind == "hgbr_65_tree":
            return m_hgb.predict(z65)
        if kind == "super_crowd_stack":
            return stack_w[0] * m_r65.predict(z65) + stack_w[1] * m_hub.predict(z65) + stack_w[2] * m_hgb.predict(z65)
        raise ValueError(kind)

    starts, months = [], set()
    for t, r in enumerate(hist.rows):
        if r["period"] < "2025001" or t + 12 >= len(hist.rows):
            continue
        m = r["date"][:7]
        if m not in months:
            months.add(m)
            starts.append(t)

    out = {"data_last": hist.rows[-1]["period"], "stack_weights": stack_w.tolist(), "models": {}}
    for kind in ("ridge_49_baseline", "ridge_65_pairwise", "huber_65_robust", "hgbr_65_tree", "super_crowd_stack"):
        pp = pred_all(kind, X49, X65)
        yrs = {}
        for yr in ("2025", "2026"):
            sel = np.flatnonzero(np.char.startswith(per, yr))
            q20 = np.quantile(pp[sel], 0.20)
            q80 = np.quantile(pp[sel], 0.80)
            yrs[yr] = {
                "n": int(len(sel)),
                "spearman": float(spearmanr(pp[sel], y[sel]).statistic),
                "log_rmse": float(np.sqrt(np.mean((pp[sel] - y[sel]) ** 2))),
                "realized_crowd_bottom20_median": float(np.median(np.exp(y[sel][pp[sel] <= q20]))),
                "realized_crowd_top20_median": float(np.median(np.exp(y[sel][pp[sel] >= q80]))),
            }
        curves, ratios = [], []
        for t in starts:
            rng = np.random.default_rng(61000 + t)
            cand = np.sort(np.array([rng.choice(33, 6, replace=False) + 1 for _ in range(3000)]), axis=1)
            st0 = hist.state(t)
            pp0 = pred_all(kind, sc.features(cand, st0), super_features(cand, st0, pair_states[t]))
            lo_q, hi_q = np.quantile(pp0, [0.03, 0.10])
            held = cand[(pp0 >= lo_q) & (pp0 <= hi_q)][:40]
            curve = [
                float(np.exp(pred_all(kind, sc.features(held, hist.state(t + j)), super_features(held, hist.state(t + j), pair_states[t + j]))).mean())
                for j in range(13)
            ]
            curves.append(curve)
            ratios.append(curve[0] / float(np.exp(pp0).mean()))
        curves_arr = np.asarray(curves)
        out["models"][kind] = {
            "years": yrs,
            "causal_monthly_hold": {
                "months": len(starts),
                "start_vs_random_ratio": float(np.mean(ratios)),
                "monthly_drift": float(curves_arr.mean() / curves_arr[:, 0].mean() - 1.0),
            },
        }

    # Generate December 2026 causal low-crowding 6+10 monthly hold recommendations using Super-Crowd Stack!
    rng_now = np.random.default_rng(20261204)
    cand_now = np.sort(np.array([rng_now.choice(33, 6, replace=False) + 1 for _ in range(25000)]), axis=1)
    cand_now = np.unique(cand_now, axis=0)
    st_now = hist.state(len(hist.rows))
    pp_now = pred_all("super_crowd_stack", sc.features(cand_now, st_now), super_features(cand_now, st_now, pair_states[-1]))
    # Validated 3%..8% causal band, picking 5 maximally disjoint red combinations!
    lo_b, hi_b = np.quantile(pp_now, [0.03, 0.08])
    band_idx = np.flatnonzero((pp_now >= lo_b) & (pp_now <= hi_b))
    band_idx = band_idx[np.argsort(pp_now[band_idx])]
    chosen_reds = []
    used_balls: set[int] = set()
    for idx_c in band_idx:
        row_c = cand_now[idx_c].tolist()
        if len(set(row_c) & used_balls) <= 1:
            chosen_reds.append({"reds": row_c, "predicted_crowding_ratio": round(float(math.exp(pp_now[idx_c])), 4)})
            used_balls.update(row_c)
            if len(chosen_reds) == 5:
                break

    b_pop = sc.blue_popularity([r for r in hist.rows if r["period"] < "2025001"])
    b_gap = hist.blue_gap(len(hist.rows))
    # Anti-popular blues (people chase long-omitted blues and lucky 06/08/09, avoid recent blues)
    b_score = {b: b_pop[b] * (1.0 + 0.012 * min(float(b_gap[b - 1]), 25.0)) for b in range(1, 17)}
    recommended_blues10 = sorted(sorted(b_score, key=lambda b: b_score[b])[:10])

    out["december_2026_monthly_hold"] = {
        "structure": "6红 + 10蓝 复式 (单票20元，刚好满足双色球派奖单票>=20元门槛)",
        "recommended_red_sets": chosen_reds,
        "recommended_10_blues": recommended_blues10,
        "note": "Optimizes conditional payout sharing (anti-crowding) + promo eligibility, NOT draw probability.",
    }
    (HERE / "ssq_super_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in out["models"].items():
        print(k, "2025 rho=", round(v["years"]["2025"]["spearman"], 4), "2026 rho=", round(v["years"]["2026"]["spearman"], 4),
              "hold_ratio=", round(v["causal_monthly_hold"]["start_vs_random_ratio"], 4))


if __name__ == "__main__":
    fit_and_eval()
