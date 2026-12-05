"""Sync SSQ Super-Crowding Stack (`super_crowd_stack`) up to the latest official CWL draw (2026139)
and generate strictly aligned [0.03, 0.10] causal monthly hold 6红+10蓝 tickets for December 2026."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import ssqcrowd as sc  # noqa: E402
from ssq_super_hold import build_pairwise_co_pop, super_features  # noqa: E402


def parse_official_ssq_extras(existing_last: str) -> list[dict]:
    snaps = sorted((HERE / "official_snapshots").glob("ssq_*.json"))
    if not snaps:
        return []
    data = json.loads(snaps[-1].read_text(encoding="utf-8"))
    extras = sorted([r for r in data["result"] if r["code"] > existing_last], key=lambda r: int(r["code"]))
    parsed = []
    for r in extras:
        reds = [int(v) for v in r["red"].split(",")]
        blue = int(r["blue"])
        sales = float(r.get("sales") or 0)
        pool = float(r.get("poolmoney") or 0)
        tiers = {}
        for idx_g, g in enumerate(r.get("prizegrades") or []):
            t_num = str(g.get("typenum") or "0").replace(",", "").strip()
            t_mon = str(g.get("typemoney") or "0").replace(",", "").strip()
            if idx_g < 6 and t_num.isdigit():
                tiers[idx_g] = (int(t_num), float(t_mon) if t_mon.replace(".", "").isdigit() else 0.0)
        parsed.append({
            "period": r["code"],
            "date": r["date"][:10],
            "reds": reds,
            "blue": blue,
            "sales": sales,
            "pool": pool,
            "tiers": [tiers.get(i, (0, 0.0)) for i in range(6)],
            "tail": ["0"],
        })
    return parsed


def main() -> None:
    hist = sc.History()
    extras = parse_official_ssq_extras(hist.rows[-1]["period"])
    if extras:
        hist.rows.extend(extras)
        # Rebuild History state arrays cleanly with extended rows
        n = len(hist.rows)
        hist.mat = np.zeros((n, 33))
        for i, r in enumerate(hist.rows):
            hist.mat[i, np.array(r["reds"]) - 1] = 1
        hist.cum = np.vstack([np.zeros((1, 33)), np.cumsum(hist.mat, 0)])
        hist.last = np.full((n + 1, 33), -1.0)
        for i in range(n):
            hist.last[i + 1] = np.where(hist.mat[i] > 0, i, hist.last[i])
        hist.blue_last = np.full((n + 1, 16), -1.0)
        for i, r in enumerate(hist.rows):
            hist.blue_last[i + 1] = hist.blue_last[i]
            hist.blue_last[i + 1, r["blue"] - 1] = i

    _, pair_states = build_pairwise_co_pop(hist)
    X65, y, per = [], [], []
    for t, r in enumerate(hist.rows):
        if r["period"] >= "2014001" and r["sales"] > 0 and r["tiers"][1][0] > 0:
            X65.append(super_features(np.array([r["reds"]]), hist.state(t), pair_states[t])[0])
            y.append(math.log(sc.crowd(r)))
            per.append(r["period"])
    X65, y, per = map(np.asarray, (X65, y, per))
    tr = np.flatnonzero(per < "2025001")
    mu65, sd65 = X65[tr].mean(0), X65[tr].std(0)
    sd65[sd65 < 1e-8] = 1.0
    Z_tr = (X65[tr] - mu65) / sd65

    base_res = json.loads((HERE / "ssq_super_results.json").read_text(encoding="utf-8"))
    w = np.asarray(base_res["stack_weights"])
    m_r65 = Ridge(alpha=300.0).fit(Z_tr, y[tr])
    m_hub = HuberRegressor(alpha=50.0, max_iter=500).fit(Z_tr, y[tr])
    m_hgb = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=7, min_samples_leaf=80, l2_regularization=50.0, random_state=42).fit(Z_tr, y[tr])

    rng = np.random.default_rng(20261204)
    cand = np.unique(np.sort(np.array([rng.choice(33, 6, replace=False) + 1 for _ in range(25000)]), axis=1), axis=0)
    st_now = hist.state(len(hist.rows))
    Z_now = np.clip((super_features(cand, st_now, pair_states[-1]) - mu65) / sd65, -10, 10)
    pp_now = w[0] * m_r65.predict(Z_now) + w[1] * m_hub.predict(Z_now) + w[2] * m_hgb.predict(Z_now)

    # Exact [0.03, 0.10] band matching backtest protocol!
    lo_b, hi_b = np.quantile(pp_now, [0.03, 0.10])
    band_idx = np.flatnonzero((pp_now >= lo_b) & (pp_now <= hi_b))
    band_idx = band_idx[np.argsort(pp_now[band_idx])]
    chosen = []
    used: set[int] = set()
    for idx_c in band_idx:
        row_c = cand[idx_c].tolist()
        if len(set(row_c) & used) <= 1:
            chosen.append({"reds": row_c, "predicted_crowding_ratio": round(float(math.exp(pp_now[idx_c])), 4)})
            used.update(row_c)
            if len(chosen) == 5:
                break

    b_pop = sc.blue_popularity([r for r in hist.rows if r["period"] < "2025001"])
    b_gap = hist.blue_gap(len(hist.rows))
    b_score = {b: b_pop[b] * (1.0 + 0.012 * min(float(b_gap[b - 1]), 25.0)) for b in range(1, 17)}
    blues10 = sorted(sorted(b_score, key=lambda b: b_score[b])[:10])

    synced = {
        "synced_through_official_period": hist.rows[-1]["period"],
        "synced_through_date": hist.rows[-1]["date"],
        "band_quantiles": [0.03, 0.10],
        "recommended_red_sets_synced": chosen,
        "recommended_10_blues_synced": blues10,
    }
    (HERE / "ssq_synced_2026139.json").write_text(json.dumps(synced, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(synced, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
