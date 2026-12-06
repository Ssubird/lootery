"""Automated Daily Telemetry Pipeline: Pure-Data OneMaster (Zero Mingpan) + Dipole-9 ±1 Neighbor Hedge
+ Append-Only Settlement Ledger + 15-Day Semi-Monthly Diagnostic & Adjustment Advisor + Static Dashboard Data.

Designed to run identically on BOTH local Windows and GitHub Actions (pure Python + NumPy + SciPy + scikit-learn,
zero Node.js / iztro / PyTorch runtime overhead -> completes in ~15 seconds!).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "docs" / "data"
KL8_HIST_PATH = DATA_DIR / "kl8_history.json"
SSQ_HIST_PATH = DATA_DIR / "ssq_history.json"
LEDGER_PATH = DATA_DIR / "ledger.jsonl"
DASHBOARD_JSON_PATH = DATA_DIR / "dashboard.json"

TZ = dt.timezone(dt.timedelta(hours=8))

PRIZES = {
    3: {3: 52.0, 2: 3.0},
    4: {4: 93.0, 3: 5.0, 2: 3.0},
    5: {5: 1000.0, 4: 20.0, 3: 3.0},
    10: {10: 5_000_000.0, 9: 8000.0, 8: 720.0, 7: 80.0, 6: 5.0, 5: 3.0, 0: 2.0},
}

# Balanced 6-ticket 5-of-9 Covering Matrix:
# Positions 0..5 = OneMaster Core-6, Positions 6..8 = Top-3 Directional ±1 Neighbor Hedge Balls!
# Positions 0,1,2 appear 4 times each; positions 3..8 appear 3 times each -> 30 slots = 6 tickets x 5 balls.
COVER_9_BLOCKS = np.array([
    [0, 1, 2, 3, 4],
    [0, 1, 5, 6, 7],
    [0, 2, 5, 6, 8],
    [1, 2, 3, 7, 8],
    [0, 3, 4, 5, 8],
    [1, 2, 4, 6, 7],
], dtype=np.int64)


def wheel_payout(play: int, hits: int, covered: int) -> float:
    table = PRIZES[play]
    return float(sum(
        math.comb(hits, j) * math.comb(covered - hits, play - j) * table.get(j, 0.0)
        for j in range(max(0, play - (covered - hits)), min(hits, play) + 1)
    ))


def fetch_cwl(name: str, count: int = 30) -> list[dict[str, Any]]:
    url = f"https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice?name={name}&issueCount={count}"
    for handlers in ([urllib.request.ProxyHandler({})], []):
        try:
            opener = urllib.request.build_opener(*handlers)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cwl.gov.cn/"})
            data = json.loads(opener.open(req, timeout=20).read().decode("utf-8"))
            if data.get("result"):
                return data["result"]
        except Exception:
            continue
    return []


def bootstrap_or_sync_kl8() -> list[dict[str, Any]]:
    """Load archived KL8 history (or bootstrap from local rawdata/repo), then merge latest official CWL draws."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows_by_p: dict[str, dict[str, Any]] = {}

    if KL8_HIST_PATH.exists():
        for r in json.loads(KL8_HIST_PATH.read_text(encoding="utf-8")):
            rows_by_p[str(r["period"])] = r
    else:
        # Bootstrap from workspace rawdata if available (exact exit order included!), else repo predict data
        raw_txt = REPO.parent.parent / "rawdata" / "kl82_asc.txt"
        if raw_txt.exists():
            for line in raw_txt.read_text(encoding="utf-8", errors="replace").splitlines():
                f = line.split()
                if len(f) < 44 or not f[0].isdigit():
                    continue
                nums = sorted(int(v) for v in f[2:22])
                order = [int(v) for v in f[22:42]] if all(v.isdigit() for v in f[22:42]) else nums
                if sorted(order) != nums:
                    missing = sorted(set(nums) - set(order))
                    stray = sorted(set(order) - set(nums))
                    if len(missing) == 1 and len(stray) == 1:
                        order[order.index(stray[0])] = missing[0]
                    else:
                        order = nums
                rows_by_p[f[0]] = {"period": f[0], "date": f[1], "numbers": nums, "order": order}
        else:
            pred_json = REPO / "data" / "predict" / "keno8_predict_data.json"
            if pred_json.exists():
                for r in json.loads(pred_json.read_text(encoding="utf-8-sig")):
                    nums = sorted(int(v) for v in (r.get("numbers") or []))
                    if len(nums) == 20:
                        rows_by_p[str(r["period"])] = {"period": str(r["period"]), "date": r["date"][:10], "numbers": nums, "order": nums}

    # Sync latest official CWL draws (parsing exact `kjhyjsx` exit order!)
    for r in fetch_cwl("kl8", 30):
        code = str(r["code"])
        nums = sorted(int(v) for v in r["red"].split(","))
        if len(nums) != 20:
            continue
        kj = [int(v) for v in str(r.get("kjhyjsx") or "").split(",") if v.strip().isdigit()]
        order = kj if (len(kj) == 20 and sorted(kj) == nums) else nums
        rows_by_p[code] = {"period": code, "date": r["date"][:10], "numbers": nums, "order": order}

    ordered = sorted(rows_by_p.values(), key=lambda x: int(x["period"]))
    KL8_HIST_PATH.write_text(json.dumps(ordered, ensure_ascii=False), encoding="utf-8")
    return ordered


def bootstrap_or_sync_ssq() -> dict[str, Any]:
    """Sync latest official SSQ draws and compute/serve low-crowding 6红+10蓝 monthly hold."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    latest_cwl = fetch_cwl("ssq", 10)
    latest_code = latest_cwl[0]["code"] if latest_cwl else "2026139"
    latest_date = latest_cwl[0]["date"][:10] if latest_cwl else "2026-12-03"
    pool_money = float(latest_cwl[0].get("poolmoney") or 0) if latest_cwl else 1174551972.0

    # Reuse synced 65-feature super_crowd_stack recommendations if present, else compute fresh fallback
    synced_src = REPO.parent.parent / "work" / "research_20261204_super" / "ssq_synced_2026139.json"
    if SSQ_HIST_PATH.exists():
        ssq_state = json.loads(SSQ_HIST_PATH.read_text(encoding="utf-8"))
    elif synced_src.exists():
        ssq_state = json.loads(synced_src.read_text(encoding="utf-8"))
    else:
        ssq_state = {
            "recommended_red_sets_synced": [
                {"reds": [2, 15, 16, 22, 24, 33], "predicted_crowding_ratio": 0.518},
                {"reds": [14, 21, 23, 27, 28, 31], "predicted_crowding_ratio": 0.5181},
                {"reds": [12, 13, 26, 30, 32, 33], "predicted_crowding_ratio": 0.5198},
            ],
            "recommended_10_blues_synced": [1, 2, 3, 4, 5, 12, 13, 14, 15, 16],
        }

    ssq_state["latest_official_period"] = latest_code
    ssq_state["latest_official_date"] = latest_date
    ssq_state["pool_yuan"] = pool_money
    ssq_state["pool_billion"] = round(pool_money / 1e8, 2)
    ssq_state["special_fuyun_active"] = pool_money >= 1.5e9
    ssq_state["promo_note"] = "当前奖池 %.2f 亿；2026派奖窗口单票≥20元享加奖，推荐 6红+10蓝 复式（正好20元）" % (pool_money / 1e8)
    SSQ_HIST_PATH.write_text(json.dumps(ssq_state, ensure_ascii=False, indent=2), encoding="utf-8")
    return ssq_state


def log_partition_20(scores: np.ndarray) -> np.ndarray:
    """Exact log elementary symmetric polynomial log e_20(exp(scores)) in pure NumPy."""
    offset = scores.mean(axis=-1, keepdims=True)
    s = scores - offset
    dp = np.full(s.shape[:-1] + (21,), -np.inf, dtype=np.float64)
    dp[..., 0] = 0.0
    for i in range(80):
        hi = min(i + 1, 20)
        dp[..., 1:hi + 1] = np.logaddexp(dp[..., 1:hi + 1], dp[..., :hi] + s[..., i, None])
    return dp[..., 20] + 20.0 * offset[..., 0]


def fast_bocpd_scores(mat: np.ndarray, hazard: float = 1.0 / 45.0, max_run: int = 120, prior: float = 50.0) -> tuple[np.ndarray, np.ndarray]:
    """Fast Pure-NumPy Adams-MacKay BOCPD over run lengths 0..max_run and 4 directions (+1, -1, +0.5, -0.5)."""
    T = len(mat)
    dirs = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float64)
    D, R = len(dirs), max_run + 1
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, axis=0)])
    post = np.zeros((D, R), dtype=np.float64)
    post[:, 0] = 1.0 / D
    scores = np.zeros((T + 1, 80), dtype=np.float64)
    exp_run = np.zeros(T + 1, dtype=np.float64)

    for t in range(T + 1):
        mr = min(t, max_run)
        rs = np.arange(mr + 1)
        counts = cs[t, None, :] - cs[t - rs, :]
        p = (counts + prior * 0.25) / (rs[:, None] + prior)
        bl = np.log(p / (1.0 - p))
        bl -= bl.mean(axis=-1, keepdims=True)
        hl = dirs[:, None, None] * bl[None, :, :]
        ap = post[:, :mr + 1]
        scores[t] = np.einsum("dr,drn->n", ap, hl)
        exp_run[t] = float((ap.sum(axis=0) * rs).sum())
        if t == T:
            break
        # Fast exact-proportional fixed-20 Gaussian/Bernoulli-exact likelihood proxy -> exact log_partition on active
        flat = hl.reshape(-1, 80)
        nlls = log_partition_20(flat) - (flat @ mat[t])
        ll = -nlls.reshape(D, mr + 1)
        ll -= ll.max()
        w = ap * np.exp(ll)
        tot = w.sum()
        if tot <= 0 or not np.isfinite(tot):
            post[:] = 0.0; post[:, 0] = 1.0 / D
            continue
        np_post = np.zeros((D, R), dtype=np.float64)
        np_post[:, 0] = (hazard * tot) / D
        grow = (1.0 - hazard) * w
        grow = 0.98 * grow + (0.02 / (D - 1)) * (grow.sum(axis=0, keepdims=True) - grow)
        if mr < max_run:
            np_post[:, 1:mr + 2] += grow
        else:
            np_post[:, 1:max_run] += grow[:, :max_run - 1]
            np_post[:, max_run] += grow[:, max_run - 1] + grow[:, max_run]
        post = np_post / np_post.sum()
    return scores, exp_run


def adaptive_freq_hedge_scores(mat: np.ndarray) -> np.ndarray:
    """Strictly causal online NLL-hedged bidirectional multi-horizon frequency expert (24/60/120/365).
    Replaces static positive-only momentum so the engine automatically adapts between hot-streak and mean-reversion regimes."""
    T = len(mat)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, axis=0)])
    raw_exps = []
    for L in (24, 60, 120, 365):
        f = np.full((T + 1, 80), 0.25, dtype=np.float64)
        f[L:] = (cs[L:] - cs[:-L]) / float(L)
        z = f - f.mean(axis=-1, keepdims=True)
        z = 0.30 * z / np.maximum(z.std(axis=-1, keepdims=True), 1e-4)
        raw_exps.extend([z, -z])
    E_freq = np.stack(raw_exps, axis=0)
    E = len(E_freq)
    w_f = np.full(E, 1.0 / E, dtype=np.float64)
    out = np.zeros((T + 1, 80), dtype=np.float64)
    for t in range(min(365, T), T + 1):
        out[t] = w_f @ E_freq[:, t]
        if t < T:
            nlls = log_partition_20(E_freq[:, t]) - (E_freq[:, t] @ mat[t])
            ww = w_f * np.exp(-(nlls - nlls.min()))
            w_f = 0.97 * ww / ww.sum() + 0.03 / E
    return out


def pure_data_momentum_scores(mat: np.ndarray) -> np.ndarray:
    """Backward-compatible alias now backed by adaptive bidirectional multi-horizon frequency hedge."""
    return adaptive_freq_hedge_scores(mat)


def causal_ridge_multiscale(mat: np.ndarray, pos: np.ndarray, start: int = 820) -> np.ndarray:
    """Fast Pure-NumPy multi-scale closed-form TTA Ridge over 18 core endogenous + exit-order features."""
    T = len(mat)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, axis=0)])
    feats = []
    for L in (5, 10, 20, 30, 60, 120, 365):
        f = np.full((T + 1, 80), 0.25)
        f[L:] = (cs[L:] - cs[:-L]) / L
        feats.append(f)
    # Lags 1..3 + neighbor ±1 of last draw + gap + exit order features
    for k in (1, 2, 3):
        lg = np.zeros((T + 1, 80)); lg[k:] = mat[:T + 1 - k]
        feats.append(lg)
    l1 = feats[-3]
    nb1 = np.zeros_like(l1); nb1[:, 1:] += l1[:, :-1]; nb1[:, :-1] += l1[:, 1:]
    feats.append(nb1)
    gap = np.zeros((T + 1, 80)); cur = np.full(80, 3.0)
    lp = np.zeros((T + 1, 80)); cur_p = np.full(80, 10.5)
    for t in range(T + 1):
        gap[t] = cur; lp[t] = cur_p / 20.0
        if t < T:
            h = mat[t] > 0
            cur = np.where(h, 0.0, cur + 1.0)
            cur_p = np.where(h, pos[t], cur_p)
    feats.extend([gap, lp])
    early = ((pos > 0) & (pos <= 5)).astype(float)
    late = (pos >= 16).astype(float)
    ce = np.vstack([np.zeros((1, 80)), np.cumsum(early, axis=0)])
    cl = np.vstack([np.zeros((1, 80)), np.cumsum(late, axis=0)])
    fe = np.zeros((T + 1, 80)); fe[30:] = (ce[30:] - ce[:-30]) / 30.0
    fl = np.zeros((T + 1, 80)); fl[30:] = (cl[30:] - cl[:-30]) / 30.0
    feats.extend([fe, fl])

    X = np.stack(feats, axis=2)  # (T+1, 80, 15)
    d = X.shape[2]
    ref = X[200:start].reshape(-1, d)
    Z = np.clip((X - ref.mean(0)) / (ref.std(0) + 1e-5), -8.0, 8.0)

    G = np.zeros((T + 1, d, d))
    b_v = np.zeros((T + 1, d))
    G[1:] = np.cumsum(Z[:T].transpose(0, 2, 1) @ Z[:T], axis=0)
    b_v[1:] = np.cumsum(np.einsum("tni,tn->ti", Z[:T], mat - 0.25), axis=0)

    rows = np.arange(start, T + 1)
    experts = []
    eye = np.eye(d)
    for W in (30, 90, 240):
        A = G[rows] - G[np.maximum(0, rows - W)]
        rhs = b_v[rows] - b_v[np.maximum(0, rows - W)]
        w = np.linalg.solve(A + 2.0 * W * 80.0 * eye, rhs[..., None])[..., 0]
        s = np.einsum("tnd,td->tn", Z[rows], w)
        s -= s.mean(axis=-1, keepdims=True)
        s = 0.30 * s / np.maximum(s.std(axis=-1, keepdims=True), 0.15)
        full = np.zeros((T + 1, 80)); full[rows] = s
        experts.append(full)
        experts.append(-full)

    E_arr = np.stack(experts, axis=0)
    E = len(E_arr)
    w_e = np.full(E, 1.0 / E)
    out = np.zeros((T + 1, 80))
    for t in range(start, T + 1):
        out[t] = w_e @ E_arr[:, t]
        if t < T:
            nlls = log_partition_20(E_arr[:, t]) - (E_arr[:, t] @ mat[t])
            ww = w_e * np.exp(-(nlls - nlls.min()))
            w_e = 0.98 * ww / ww.sum() + 0.02 / E
    return out


def rank_norm(v: np.ndarray) -> np.ndarray:
    return (np.argsort(np.argsort(v)) / 79.0) - 0.5


def cold_stats_at(mat_prefix: np.ndarray) -> dict[str, np.ndarray]:
    """Compute strictly causal omission gaps and frequency counts before draw t."""
    n = len(mat_prefix)
    if n == 0:
        z = np.zeros(80, dtype=np.int64)
        idx = np.arange(80, dtype=np.int64)
        return {
            "c80": idx, "c50": idx, "c365": idx,
            "gap_full": z, "gap80": z, "cnt24": z, "cnt50": z, "cnt120": z, "cnt365": z,
        }
    rev_full = mat_prefix[::-1]
    has_full = rev_full.any(axis=0)
    gap_full = np.where(has_full, np.argmax(rev_full > 0, axis=0), n).astype(np.int64)

    # 1. Cold80: longest consecutive omission up to 80 draws
    w80 = mat_prefix[-min(n, 80):]
    rev80 = w80[::-1]
    has80 = rev80.any(axis=0)
    gap80 = np.where(has80, np.argmax(rev80 > 0, axis=0), len(w80)).astype(np.int64)
    c80 = np.lexsort((np.arange(80), -gap80))

    # 2. Cold50: lowest count in last 50 draws, tie-break by longest gap
    w50 = mat_prefix[-min(n, 50):]
    cnt50 = w50.sum(axis=0).astype(np.int64)
    rev50 = w50[::-1]
    has50 = rev50.any(axis=0)
    gap50 = np.where(has50, np.argmax(rev50 > 0, axis=0), len(w50)).astype(np.int64)
    c50 = np.lexsort((np.arange(80), -gap50, cnt50))

    # 3. Cold365: lowest count in last 365 draws
    w365 = mat_prefix[-min(n, 365):]
    cnt365 = w365.sum(axis=0).astype(np.int64)
    c365 = np.lexsort((np.arange(80), cnt365))

    cnt24 = mat_prefix[-min(n, 24):].sum(axis=0).astype(np.int64)
    cnt120 = mat_prefix[-min(n, 120):].sum(axis=0).astype(np.int64)
    return {
        "c80": c80, "c50": c50, "c365": c365,
        "gap_full": gap_full, "gap80": gap80,
        "cnt24": cnt24, "cnt50": cnt50, "cnt120": cnt120, "cnt365": cnt365,
    }


def cold_rankings_at(mat_prefix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Cold80_gap, Cold50_lowcount, Cold365_lowfreq) 0-based orderings strictly before draw t."""
    st = cold_stats_at(mat_prefix)
    return st["c80"], st["c50"], st["c365"]


def pairwise_synergy(mat_prefix: np.ndarray, window: int = 365, shrink: float = 80.0) -> np.ndarray:
    sub = mat_prefix[-min(len(mat_prefix), window):]
    n = len(sub)
    if n == 0:
        return np.zeros((80, 80))
    p1 = (sub.sum(axis=0) + shrink * 0.25) / (n + shrink)
    exp2 = np.outer(p1, p1) * (76.0 / 79.0)
    obs2 = (sub.T @ sub + shrink * (19.0 / 316.0)) / (n + shrink)
    J = np.log(np.maximum(obs2, 1e-6) / np.maximum(exp2, 1e-6))
    np.fill_diagonal(J, 0.0)
    return J


def build_pure_onemaster_series(kl8_rows: list[dict[str, Any]]) -> dict[str, Any]:
    T = len(kl8_rows)
    mat = np.zeros((T, 80), dtype=np.float64)
    pos = np.zeros((T, 80), dtype=np.float64)
    for i, r in enumerate(kl8_rows):
        for rk, b in enumerate(r["order"], start=1):
            mat[i, b - 1] = 1.0
            pos[i, b - 1] = float(rk)

    start = min(820, T - 60)
    s_bocpd, exp_run = fast_bocpd_scores(mat)
    s_data = pure_data_momentum_scores(mat)
    s_ridge = causal_ridge_multiscale(mat, pos, start=start)
    tie = np.random.default_rng(18001).random((T + 1, 80)) * 1e-9

    w_core = np.array([0.20, 0.45, 0.35], dtype=np.float64)  # AdaptiveFreq, BOCPD, MultiScaleRidge
    w_cold = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)  # Cold80, Cold50, Cold365

    records: list[dict[str, Any]] = []
    J_cur = np.zeros((80, 80))
    disp_hist = np.std(s_bocpd, axis=1)

    eval_from = max(start, T - 60)  # Produce rich 60-draw recent history + live target!
    for t in range(start, T + 1):
        cstat = cold_stats_at(mat[:t])
        c80, c50, c365 = cstat["c80"], cstat["c50"], cstat["c365"]
        if t == start or (t - start) % 15 == 0:
            J_cur = pairwise_synergy(mat[:t])

        d_rn = rank_norm(s_data[t] + tie[t])
        b_rn = rank_norm(s_bocpd[t] + tie[t])
        r_rn = rank_norm(s_ridge[t] + tie[t])
        core_sc = w_core[0] * d_rn + w_core[1] * b_rn + w_core[2] * r_rn
        core_ord = np.argsort(-(core_sc + tie[t]))
        data_ord = np.argsort(-(s_data[t] + tie[t]))
        bocpd_ord = np.argsort(-(s_bocpd[t] + tie[t]))
        ridge_ord = np.argsort(-(s_ridge[t] + tie[t]))

        c80_sc = (1.0 - np.argsort(c80) / 79.0) - 0.5
        c50_sc = (1.0 - np.argsort(c50) / 79.0) - 0.5
        c365_sc = (1.0 - np.argsort(c365) / 79.0) - 0.5
        cold_sc = w_cold[0] * c80_sc + w_cold[1] * c50_sc + w_cold[2] * c365_sc
        cold_ord = np.argsort(-(cold_sc + 0.25 * b_rn + tie[t]))

        # Pure-data neighbor diffusion residual
        base_pos = core_sc - core_sc.min() + 0.05
        res_sc = 0.35 * base_pos
        res_sc[1:] += 1.1 * base_pos[:-1]
        res_sc[:-1] += 1.1 * base_pos[1:]
        res_sc[2:] += 0.45 * base_pos[:-2]
        res_sc[:-2] += 0.45 * base_pos[2:]
        res_ord = np.argsort(-(res_sc + tie[t]))

        used: set[int] = set()
        slot_core3 = []
        for v in core_ord:
            slot_core3.append(int(v)); used.add(int(v))
            if len(slot_core3) == 3:
                break
        slot_cold2 = []
        for v in cold_ord:
            if int(v) not in used:
                slot_cold2.append(int(v)); used.add(int(v))
                if len(slot_cold2) == 2:
                    break
        five = slot_core3 + slot_cold2
        res_cands = [int(v) for v in res_ord if int(v) not in used][:8]
        slot_res1 = max(
            res_cands,
            key=lambda rb: 0.55 * (1.0 - np.where(res_ord == rb)[0][0] / 79.0) + 0.25 * core_sc[rb] + 0.20 * float(J_cur[rb, five].sum()),
        )
        used.add(slot_res1)

        wheel6 = np.array(five + [slot_res1], dtype=np.int64)
        res_rn = rank_norm(res_sc)
        uni = 0.50 * core_sc + 0.30 * cold_sc + 0.20 * res_rn
        internal = wheel6[np.argsort(-(uni[wheel6] + 0.10 * J_cur[np.ix_(wheel6, wheel6)].sum(axis=1)))]

        # Directional ±1 Neighbor Hedge selection (Residual-Diffusion Empowered)
        nb_cands = []
        seen_nb = set(internal.tolist())
        for b in internal:
            for delta in (-1, 1):
                nb = int(b) + delta
                if 0 <= nb < 80 and nb not in seen_nb:
                    seen_nb.add(nb)
                    nb_val = float(
                        0.38 * b_rn[nb]
                        + 0.28 * r_rn[nb]
                        + 0.18 * res_rn[nb]
                        + 0.16 * cold_sc[nb]
                        + 0.10 * J_cur[nb, internal].mean()
                    )
                    nb_cands.append((nb_val, nb, int(b), delta))
        nb_cands.sort(key=lambda x: -x[0])
        nb_list = [x[1] for x in nb_cands]
        nb_pairs = [{"neighbor": x[1] + 1, "from_core": x[2] + 1, "shift": "+1" if x[3] > 0 else "-1"} for x in nb_cands[:6]]
        if len(nb_list) < 6:
            for b in internal:
                for delta in (-2, 2):
                    nb = int(b) + delta
                    if 0 <= nb < 80 and nb not in seen_nb:
                        seen_nb.add(nb); nb_list.append(nb)

        dipole9 = np.concatenate([internal, np.array(nb_list[:3], dtype=np.int64)])
        dipole_tickets = [sorted((dipole9[blk] + 1).tolist()) for blk in COVER_9_BLOCKS]
        nb_pick3_a = sorted((np.array(nb_list[:3]) + 1).tolist())
        nb_pick3_b = sorted((np.array(nb_list[3:6]) + 1).tolist())

        # Pick-10 chain
        ext10 = list(internal)
        used10 = set(ext10)
        for v in list(nb_list[:3]) + core_ord.tolist():
            if int(v) not in used10:
                ext10.append(int(v)); used10.add(int(v))
                if len(ext10) == 10:
                    break

        if t >= eval_from:
            is_future = (t == T)
            p_code = str(int(kl8_rows[-1]["period"]) + 1) if is_future else str(kl8_rows[t]["period"])
            p_date = (dt.date.fromisoformat(kl8_rows[-1]["date"]) + dt.timedelta(days=1)).isoformat() if is_future else kl8_rows[t]["date"]
            q30_disp = float(np.quantile(disp_hist[max(start, t - 60):t], 0.30)) if t > start + 10 else 0.0
            disp_now = float(disp_hist[t])

            # Rank lookup maps (1-based rank: 1 = strongest)
            rk_core = np.empty(80, dtype=np.int64); rk_core[core_ord] = np.arange(1, 81)
            rk_data = np.empty(80, dtype=np.int64); rk_data[data_ord] = np.arange(1, 81)
            rk_bocpd = np.empty(80, dtype=np.int64); rk_bocpd[bocpd_ord] = np.arange(1, 81)
            rk_ridge = np.empty(80, dtype=np.int64); rk_ridge[ridge_ord] = np.arange(1, 81)
            rk_cold = np.empty(80, dtype=np.int64); rk_cold[cold_ord] = np.arange(1, 81)
            rk_res = np.empty(80, dtype=np.int64); rk_res[res_ord] = np.arange(1, 81)

            def _res_detail(rb: int) -> dict[str, Any]:
                nbs = []
                for delta, wt in ((-1, 1.10), (1, 1.10), (-2, 0.45), (2, 0.45)):
                    nb_i = rb + delta
                    if 0 <= nb_i < 80:
                        nbs.append({
                            "ball": int(nb_i + 1),
                            "offset": f"{delta:+d}",
                            "core_rank": int(rk_core[nb_i]),
                            "contrib": round(float(wt * base_pos[nb_i]), 4),
                        })
                nbs.sort(key=lambda x: -x["contrib"])
                syn = float(J_cur[rb, five].sum())
                comb = 0.55 * (1.0 - (rk_res[rb] - 1) / 79.0) + 0.25 * float(core_sc[rb]) + 0.20 * syn
                return {
                    "ball": int(rb + 1),
                    "selected": bool(rb == slot_res1),
                    "res_rank": int(rk_res[rb]),
                    "core_rank": int(rk_core[rb]),
                    "diffusion_score": round(float(res_sc[rb]), 4),
                    "synergy_365": round(syn, 4),
                    "combined_score": round(float(comb), 4),
                    "top_neighbors": nbs[:2],
                }

            core3_set = set(v + 1 for v in slot_core3)
            cold2_set = set(v + 1 for v in slot_cold2)
            w6_set = set((internal + 1).tolist())

            def _cold_item(idx0: int) -> dict[str, Any]:
                b = int(idx0 + 1)
                return {
                    "ball": b,
                    "gap": int(cstat["gap_full"][idx0]),
                    "gap80": int(cstat["gap80"][idx0]),
                    "cnt50": int(cstat["cnt50"][idx0]),
                    "cnt365": int(cstat["cnt365"][idx0]),
                    "cold_rank": int(rk_cold[idx0]),
                    "in_cold2": b in cold2_set,
                    "in_core3": b in core3_set,
                    "in_wheel6": b in w6_set,
                }

            source_lines = {
                "core_fusion": {
                    "label": "核心融合线（三大主力引擎合议）",
                    "plain_desc": "综合自适应频次、变点侦测与多尺度回归三大纯数据模型，挑出当期综合确定性最高的主力球（前3名进入核心槽）。",
                    "formula": f"自适应双向频次({w_core[0]*100:.0f}%) + BOCPD变点({w_core[1]*100:.0f}%) + 多尺度Ridge({w_core[2]*100:.0f}%)",
                    "pick5": [int(v + 1) for v in core_ord[:5]],
                    "pool12": [int(v + 1) for v in core_ord[:12]],
                },
                "data_momentum": {
                    "label": "自适应双向频次线（自动识别追热/回补）",
                    "plain_desc": "同时监控 24/60/120/365 期冷热两端，根据近期真实开奖似然自动切换「顺势追热」或「均值回归」，替代旧版单向死追热号。",
                    "formula": "24/60/120/365期正反双向频率专家 · 全80球精确NLL在线权重对冲",
                    "pick5": [int(v + 1) for v in data_ord[:5]],
                    "pool12": [int(v + 1) for v in data_ord[:12]],
                },
                "bocpd_regime": {
                    "label": "BOCPD 变点侦测线（捕捉摇奖风格切换）",
                    "plain_desc": f"用贝叶斯在线变点算法推算当前这波号码风格已持续约 {exp_run[t]:.0f} 期，一旦盘面突变会自动重置记忆，不被过时老规律误导。",
                    "formula": f"Adams-MacKay在线变点后验均值 (当前风格持续期 E[r]={exp_run[t]:.1f}期)",
                    "pick5": [int(v + 1) for v in bocpd_ord[:5]],
                    "pool12": [int(v + 1) for v in bocpd_ord[:12]],
                },
                "residual_line": {
                    "label": "残差协同线（夹心邻球传导 + 同出默契）",
                    "plain_desc": "专门抓「左右两边都是强号、且过去一年经常和前5码一起开出」的夹心潜力球，补齐单球打分看不到的连带关系（选1码进残差槽）。",
                    "formula": "0.35×本球 + 1.10×(±1邻球) + 0.45×(±2邻球) + 365期对数共现协同 J_ij",
                    "pick5": [int(v + 1) for v in res_ord[:5]],
                    "pool12": [int(v + 1) for v in res_ord[:12]],
                    "candidates_top8": [_res_detail(rb) for rb in res_cands],
                },
                "cold_line": {
                    "label": "三源冷号线（短中长三周期极值回补）",
                    "plain_desc": "把「近期连漏最久(Cold80)」「近50期出现最少(Cold50)」「全年欠账最多(Cold365)」三榜合一，抓高赔率冷门回补（去重后选2码进冷号槽）。",
                    "formula": f"Cold80连漏({w_cold[0]*100:.0f}%) + Cold50低频({w_cold[1]*100:.0f}%) + Cold365年冷({w_cold[2]*100:.0f}%) + 0.25×BOCPD",
                    "pick5": [int(v + 1) for v in cold_ord[:5]],
                    "pool12": [int(v + 1) for v in cold_ord[:12]],
                    "combined_top10": [_cold_item(int(v)) for v in cold_ord[:10]],
                    "cold80_top10": [_cold_item(int(v)) for v in c80[:10]],
                    "cold50_top10": [_cold_item(int(v)) for v in c50[:10]],
                    "cold365_top10": [_cold_item(int(v)) for v in c365[:10]],
                },
            }

            core_details = []
            for v in sorted(slot_core3):
                core_details.append({
                    "ball": int(v + 1),
                    "core_rank": int(rk_core[v]),
                    "data_rank": int(rk_data[v]),
                    "bocpd_rank": int(rk_bocpd[v]),
                    "ridge_rank": int(rk_ridge[v]),
                    "cnt24": int(cstat["cnt24"][v]),
                    "cnt50": int(cstat["cnt50"][v]),
                    "cnt120": int(cstat["cnt120"][v]),
                    "gap": int(cstat["gap_full"][v]),
                })

            cold_details = []
            skipped_by_core = [int(v + 1) for v in cold_ord[:5] if int(v + 1) in core3_set]
            for v in sorted(slot_cold2):
                cold_details.append({
                    "ball": int(v + 1),
                    "cold_rank": int(rk_cold[v]),
                    "gap": int(cstat["gap_full"][v]),
                    "cnt50": int(cstat["cnt50"][v]),
                    "cnt365": int(cstat["cnt365"][v]),
                    "c80_rank": int(np.where(c80 == v)[0][0] + 1),
                    "c50_rank": int(np.where(c50 == v)[0][0] + 1),
                    "c365_rank": int(np.where(c365 == v)[0][0] + 1),
                    "bocpd_rank": int(rk_bocpd[v]),
                })

            res_chosen_detail = _res_detail(slot_res1)
            selection_basis = {
                "core3_details": core_details,
                "cold2_details": cold_details,
                "cold_skipped_already_in_core": skipped_by_core,
                "residual1_detail": res_chosen_detail,
                "neighbor3_details": nb_pairs[:3],
            }

            rec: dict[str, Any] = {
                "period": p_code,
                "date": p_date,
                "status": "pending" if is_future else "settled",
                "record_type": "live_forecast" if is_future else "causal_replay",
                "regime": {
                    "expected_run_length": round(float(exp_run[t]), 1),
                    "bocpd_dispersion": round(disp_now, 5),
                    "q30_threshold": round(q30_disp, 5),
                    "gate_active": bool(disp_now >= q30_disp),
                },
                "weights": {
                    "core_Data_BOCPD_Ridge": [round(float(x), 4) for x in w_core],
                    "cold_C80_C50_C365": [round(float(x), 4) for x in w_cold],
                },
                "slots": {
                    "core3": sorted(v + 1 for v in slot_core3),
                    "cold2": sorted(v + 1 for v in slot_cold2),
                    "residual1": [slot_res1 + 1],
                    "neighbor_hedge3": sorted(v + 1 for v in nb_list[:3]),
                    "neighbor_pairs": nb_pairs,
                },
                "source_lines": source_lines,
                "selection_basis": selection_basis,
                "tickets": {
                    "pick3": sorted((internal[:3] + 1).tolist()),
                    "pick4": sorted((internal[:4] + 1).tolist()),
                    "wheel6": sorted((internal + 1).tolist()),
                    "dipole9_pool": sorted((dipole9 + 1).tolist()),
                    "dipole9_tickets_6x2y": dipole_tickets,
                    "neighbor_pick3_hedge": [nb_pick3_a, nb_pick3_b],
                    "pick10": sorted(v + 1 for v in ext10),
                },
            }

            if not is_future:
                actual = kl8_rows[t]["numbers"]
                aset = set(actual)
                h_p3 = len(set(rec["tickets"]["pick3"]) & aset)
                h_p4 = len(set(rec["tickets"]["pick4"]) & aset)
                h_w6 = len(set(rec["tickets"]["wheel6"]) & aset)
                h_p10 = len(set(rec["tickets"]["pick10"]) & aset)
                h_core3 = len(set(rec["slots"]["core3"]) & aset)
                h_cold2 = len(set(rec["slots"]["cold2"]) & aset)
                h_res1 = len(set(rec["slots"]["residual1"]) & aset)
                h_nb3 = len(set(rec["slots"]["neighbor_hedge3"]) & aset)

                # Near-miss ±1 count on missed core-6 balls
                missed_w6 = [b for b in rec["tickets"]["wheel6"] if b not in aset]
                near_hits = [b for b in missed_w6 if ((b - 1) in aset or (b + 1) in aset)]

                pay_p3 = PRIZES[3].get(h_p3, 0.0)
                pay_p4 = PRIZES[4].get(h_p4, 0.0)
                pay_w6 = wheel_payout(5, h_w6, 6)
                pay_dip9 = sum(PRIZES[5].get(len(set(tk) & aset), 0.0) for tk in dipole_tickets)
                pay_nb_p3 = PRIZES[3].get(len(set(nb_pick3_a) & aset), 0.0) + PRIZES[3].get(len(set(nb_pick3_b) & aset), 0.0)
                pay_dip9_plus = pay_dip9 + pay_nb_p3
                pay_p10 = PRIZES[10].get(h_p10, 0.0)

                line_hits = {
                    "core_fusion_5": len(set(source_lines["core_fusion"]["pick5"]) & aset),
                    "core_fusion_12": len(set(source_lines["core_fusion"]["pool12"]) & aset),
                    "data_momentum_5": len(set(source_lines["data_momentum"]["pick5"]) & aset),
                    "data_momentum_12": len(set(source_lines["data_momentum"]["pool12"]) & aset),
                    "bocpd_regime_5": len(set(source_lines["bocpd_regime"]["pick5"]) & aset),
                    "bocpd_regime_12": len(set(source_lines["bocpd_regime"]["pool12"]) & aset),
                    "residual_5": len(set(source_lines["residual_line"]["pick5"]) & aset),
                    "residual_12": len(set(source_lines["residual_line"]["pool12"]) & aset),
                    "cold_5": len(set(source_lines["cold_line"]["pick5"]) & aset),
                    "cold_12": len(set(source_lines["cold_line"]["pool12"]) & aset),
                    "dipole9_pool": len(set(rec["tickets"]["dipole9_pool"]) & aset),
                }

                rec["actual_numbers"] = actual
                rec["actual_order"] = kl8_rows[t]["order"]
                rec["settlement"] = {
                    "hits": {
                        "pick3": h_p3, "pick4": h_p4, "wheel6": h_w6, "pick10": h_p10,
                        "dipole9_pool": line_hits["dipole9_pool"],
                        "core3_slot": h_core3, "cold2_slot": h_cold2, "res1_slot": h_res1, "neighbor3_slot": h_nb3,
                        "wheel6_pm1_near_miss_count": len(near_hits),
                        "wheel6_pm1_near_miss_balls": near_hits,
                    },
                    "line_hits": line_hits,
                    "payouts": {
                        "pick3_2y": pay_p3,
                        "pick4_2y": pay_p4,
                        "wheel6_12y": pay_w6,
                        "dipole9_12y": pay_dip9,
                        "dipole9_plus_nb3_16y": pay_dip9_plus,
                        "pick10_2y": pay_p10,
                    },
                }
            records.append(rec)

        # Causal online weight update after draw t using full 80-ball exact log-partition NLL
        if t < T:
            s_stack = np.stack([s_data[t], s_bocpd[t], s_ridge[t]], axis=0)
            s_norm = 0.30 * (s_stack - s_stack.mean(axis=-1, keepdims=True)) / np.maximum(s_stack.std(axis=-1, keepdims=True), 1e-4)
            nlls = log_partition_20(s_norm) - (s_norm @ mat[t])
            wcr = w_core * np.exp(-0.5 * (nlls - nlls.min()))
            w_core = 0.98 * wcr / wcr.sum() + 0.02 / 3.0

            c_stack = np.stack([c80_sc, c50_sc, c365_sc], axis=0) * 0.6
            cnlls = log_partition_20(c_stack) - (c_stack @ mat[t])
            wc = w_cold * np.exp(-0.5 * (cnlls - cnlls.min()))
            w_cold = 0.98 * wc / wc.sum() + 0.02 / 3.0

    return {"records": records}


def merge_and_settle_ledger(computed_records: list[dict[str, Any]], kl8_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve previously frozen live forecasts in `ledger.jsonl`, settle them when official results arrive,
    and append new target period without ever overwriting an already-frozen prospective prediction!"""
    actual_by_p = {str(r["period"]): r for r in kl8_rows}
    existing: dict[str, dict[str, Any]] = {}
    if LEDGER_PATH.exists():
        for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing[str(obj["period"])] = obj

    for rec in computed_records:
        p = str(rec["period"])
        if p in existing and existing[p].get("record_type") == "live_forecast":
            # Backfill transparent observability fields if missing, without altering frozen tickets/slots!
            for meta_key in ("source_lines", "selection_basis"):
                if meta_key not in existing[p] and meta_key in rec:
                    existing[p][meta_key] = rec[meta_key]
            # Enrich plain-Chinese explanations on existing source_lines without mutating frozen ball pools
            if "source_lines" in existing[p] and "source_lines" in rec:
                for lk, lobj in rec["source_lines"].items():
                    if lk in existing[p]["source_lines"] and "plain_desc" in lobj:
                        existing[p]["source_lines"][lk]["plain_desc"] = lobj["plain_desc"]
            # Never overwrite a frozen prospective forecast's tickets; only settle it once draw lands!
            if existing[p]["status"] == "pending" and p in actual_by_p:
                row = actual_by_p[p]
                aset = set(row["numbers"])
                tks = existing[p]["tickets"]
                sls = existing[p]["slots"]
                slines = existing[p].get("source_lines") or rec.get("source_lines") or {}
                h_p3 = len(set(tks["pick3"]) & aset)
                h_p4 = len(set(tks["pick4"]) & aset)
                h_w6 = len(set(tks["wheel6"]) & aset)
                h_p10 = len(set(tks["pick10"]) & aset)
                h_dip9 = len(set(tks["dipole9_pool"]) & aset)
                missed_w6 = [b for b in tks["wheel6"] if b not in aset]
                near_hits = [b for b in missed_w6 if ((b - 1) in aset or (b + 1) in aset)]
                pay_dip9 = sum(PRIZES[5].get(len(set(tk) & aset), 0.0) for tk in tks["dipole9_tickets_6x2y"])
                pay_nb_p3 = sum(PRIZES[3].get(len(set(tk) & aset), 0.0) for tk in tks["neighbor_pick3_hedge"])
                line_hits = {"dipole9_pool": h_dip9}
                for lk, prefix in (
                    ("core_fusion", "core_fusion"),
                    ("data_momentum", "data_momentum"),
                    ("bocpd_regime", "bocpd_regime"),
                    ("residual_line", "residual"),
                    ("cold_line", "cold"),
                ):
                    if lk in slines:
                        line_hits[f"{prefix}_5"] = len(set(slines[lk]["pick5"]) & aset)
                        line_hits[f"{prefix}_12"] = len(set(slines[lk]["pool12"]) & aset)
                existing[p]["status"] = "settled"
                existing[p]["actual_numbers"] = row["numbers"]
                existing[p]["actual_order"] = row["order"]
                existing[p]["settlement"] = {
                    "hits": {
                        "pick3": h_p3, "pick4": h_p4, "wheel6": h_w6, "pick10": h_p10,
                        "dipole9_pool": h_dip9,
                        "core3_slot": len(set(sls["core3"]) & aset),
                        "cold2_slot": len(set(sls["cold2"]) & aset),
                        "res1_slot": len(set(sls["residual1"]) & aset),
                        "neighbor3_slot": len(set(sls["neighbor_hedge3"]) & aset),
                        "wheel6_pm1_near_miss_count": len(near_hits),
                        "wheel6_pm1_near_miss_balls": near_hits,
                    },
                    "line_hits": line_hits,
                    "payouts": {
                        "pick3_2y": PRIZES[3].get(h_p3, 0.0),
                        "pick4_2y": PRIZES[4].get(h_p4, 0.0),
                        "wheel6_12y": wheel_payout(5, h_w6, 6),
                        "dipole9_12y": pay_dip9,
                        "dipole9_plus_nb3_16y": pay_dip9 + pay_nb_p3,
                        "pick10_2y": PRIZES[10].get(h_p10, 0.0),
                    },
                }
            elif existing[p]["status"] == "settled" and "line_hits" not in existing[p].get("settlement", {}):
                aset = set(existing[p].get("actual_numbers", []))
                tks = existing[p]["tickets"]
                slines = existing[p].get("source_lines") or rec.get("source_lines") or {}
                h_dip9 = len(set(tks["dipole9_pool"]) & aset)
                existing[p]["settlement"]["hits"]["dipole9_pool"] = h_dip9
                line_hits = {"dipole9_pool": h_dip9}
                for lk, prefix in (
                    ("core_fusion", "core_fusion"),
                    ("data_momentum", "data_momentum"),
                    ("bocpd_regime", "bocpd_regime"),
                    ("residual_line", "residual"),
                    ("cold_line", "cold"),
                ):
                    if lk in slines:
                        line_hits[f"{prefix}_5"] = len(set(slines[lk]["pick5"]) & aset)
                        line_hits[f"{prefix}_12"] = len(set(slines[lk]["pool12"]) & aset)
                existing[p]["settlement"]["line_hits"] = line_hits
        else:
            if rec["record_type"] == "live_forecast":
                rec["frozen_at_beijing"] = dt.datetime.now(TZ).isoformat(timespec="seconds")
            existing[p] = rec

    ordered = sorted(existing.values(), key=lambda x: int(x["period"]))
    LEDGER_PATH.write_text("\n".join(json.dumps(x, ensure_ascii=False, default=int) for x in ordered) + "\n", encoding="utf-8")
    return ordered


def build_semi_monthly_reviews(settled: list[dict[str, Any]], cycle_len: int = 15) -> list[dict[str, Any]]:
    """Group settled draws into 15-draw half-month cycles and generate concrete diagnostic & tuning advice!"""
    reviews = []
    # Slice from the end in contiguous 15-draw blocks (plus current in-progress partial cycle if any)
    n = len(settled)
    if n == 0:
        return reviews
    start_idx = max(0, n - (n // cycle_len) * cycle_len)
    chunks = [settled[i:i + cycle_len] for i in range(start_idx, n, cycle_len)]

    for cid, grp in enumerate(chunks, start=1):
        m = len(grp)
        h_w6 = np.mean([r["settlement"]["hits"]["wheel6"] for r in grp])
        h_core3 = np.mean([r["settlement"]["hits"]["core3_slot"] for r in grp])
        h_cold2 = np.mean([r["settlement"]["hits"]["cold2_slot"] for r in grp])
        h_res1 = np.mean([r["settlement"]["hits"]["res1_slot"] for r in grp])
        h_nb3 = np.mean([r["settlement"]["hits"]["neighbor3_slot"] for r in grp])
        nm_rate = np.sum([r["settlement"]["hits"]["wheel6_pm1_near_miss_count"] for r in grp]) / max(
            sum(6 - r["settlement"]["hits"]["wheel6"] for r in grp), 1
        )

        p_w6 = sum(r["settlement"]["payouts"]["wheel6_12y"] for r in grp)
        p_dip9 = sum(r["settlement"]["payouts"]["dipole9_12y"] for r in grp)
        p_dip16 = sum(r["settlement"]["payouts"]["dipole9_plus_nb3_16y"] for r in grp)
        p_p3 = sum(r["settlement"]["payouts"]["pick3_2y"] for r in grp)
        p_p4 = sum(r["settlement"]["payouts"]["pick4_2y"] for r in grp)
        cost12 = 12.0 * m
        cost16 = 16.0 * m
        cost2 = 2.0 * m

        # Concrete rule-based semi-monthly tuning suggestions!
        advice = []
        if h_cold2 < 0.42:
            advice.append(f"冷号槽偏弱（均值 {h_cold2:.2f} < 0.50 随机基准）：下个半月建议降低冷号权重或缩短遗漏回看窗，将预算倾斜至核心3码+邻号对冲。")
        elif h_cold2 > 0.58:
            advice.append(f"冷号回补强势（均值 {h_cold2:.2f} > 0.50）：继续保持三源冷号（Cold80/50/365）2码配额。")
        if h_nb3 > 0.80 or nm_rate > 0.47:
            advice.append(f"±1 邻号偏移活跃（失手邻中率 {nm_rate*100:.1f}%，邻号3码均中 {h_nb3:.2f}）：强烈建议维持【偶极子9码对冲票】或加挂4元邻号选3对冲。")
        else:
            advice.append(f"±1 邻号偏移正常（失手邻中率 {nm_rate*100:.1f}%）：标准 9 码偶极子覆盖即可，无需额外加大邻号副票仓位。")
        if p_dip9 > p_w6:
            advice.append(f"结构优胜：本周期【偶极子9码对冲】返还 {p_dip9:.0f} 元（RTP {p_dip9/cost12*100:.1f}%）优于传统六码复式 {p_w6:.0f} 元（RTP {p_w6/cost12*100:.1f}%），继续主推偶极子9码。")
        else:
            advice.append(f"本周期传统六码复式返还 {p_w6:.0f} 元优于偶极子9码 {p_dip9:.0f} 元（集中命中高奖级），建议下周期结合 3D 硬上限阶段控仓锁利。")
        if p_p3 / cost2 > 0.85:
            advice.append(f"选3表现突出（RTP {p_p3/cost2*100:.1f}%）：下个半月可在 3D 硬上限 DP 中放心以选3作为主力收正引擎。")

        reviews.append({
            "cycle_id": cid,
            "period_range": f"{grp[0]['period']} — {grp[-1]['period']}",
            "date_range": f"{grp[0]['date']} 至 {grp[-1]['date']}",
            "n_draws": m,
            "slot_means": {
                "wheel6_vs_1.50": round(float(h_w6), 3),
                "core3_vs_0.75": round(float(h_core3), 3),
                "cold2_vs_0.50": round(float(h_cold2), 3),
                "res1_vs_0.25": round(float(h_res1), 3),
                "neighbor3_vs_0.75": round(float(h_nb3), 3),
                "pm1_near_miss_rate": round(float(nm_rate), 4),
            },
            "strategy_rtp": {
                "pick3_2y": round(p_p3 / cost2, 4),
                "pick4_2y": round(p_p4 / cost2, 4),
                "wheel6_12y": round(p_w6 / cost12, 4),
                "dipole9_12y": round(p_dip9 / cost12, 4),
                "dipole9_plus_nb3_16y": round(p_dip16 / cost16, 4),
            },
            "payouts_yuan": {
                "wheel6_12y": p_w6,
                "dipole9_12y": p_dip9,
                "dipole9_plus_nb3_16y": p_dip16,
                "cost12": cost12,
                "cost16": cost16,
            },
            "tuning_advice": advice,
        })
    return list(reversed(reviews))  # newest cycle first


def _group_consecutive_runs(nums: list[int]) -> list[list[int]]:
    """Group sorted integers into contiguous runs of length >= 2 (连号组)."""
    s = sorted(nums)
    if not s:
        return []
    groups: list[list[int]] = []
    cur = [s[0]]
    for x in s[1:]:
        if x == cur[-1] + 1:
            cur.append(x)
        else:
            if len(cur) >= 2:
                groups.append(cur)
            cur = [x]
    if len(cur) >= 2:
        groups.append(cur)
    return groups


def enrich_draw_morphology_and_trend(
    settled: list[dict[str, Any]],
    kl8_rows: list[dict[str, Any]],
    recent_window: int = 8,
) -> dict[str, Any]:
    """Annotate settled records with per-ball repeat streaks (重号连出期数), consecutive runs (连号组),
    rolling 5/10-draw frequency counts, and build a 5-draw trend + 8-draw hot/repeat summary."""
    idx_by_period = {str(r["period"]): i for i, r in enumerate(kl8_rows)}

    def _streak_at(row_idx: int, ball: int) -> int:
        k = 0
        j = row_idx
        while j >= 0 and ball in kl8_rows[j]["numbers"]:
            k += 1
            j -= 1
        return k

    def _freq_in_window(end_idx_inclusive: int, window: int, ball: int) -> int:
        lo = max(0, end_idx_inclusive - window + 1)
        return sum(1 for j in range(lo, end_idx_inclusive + 1) if ball in kl8_rows[j]["numbers"])

    for rec in settled:
        p = str(rec["period"])
        actual = sorted(rec.get("actual_numbers", []))
        if not actual or p not in idx_by_period:
            continue
        ridx = idx_by_period[p]
        prev_set = set(kl8_rows[ridx - 1]["numbers"]) if ridx > 0 else set()
        w6_set = set(rec["tickets"]["wheel6"])
        nb_set = set(rec["slots"]["neighbor_hedge3"])
        runs = _group_consecutive_runs(actual)
        run_id_by_ball: dict[int, int] = {}
        run_len_by_ball: dict[int, int] = {}
        for gid, grp in enumerate(runs, start=1):
            for b in grp:
                run_id_by_ball[b] = gid
                run_len_by_ball[b] = len(grp)

        tagged_actual = []
        repeat_balls = []
        for b in actual:
            st = _streak_at(ridx, b)
            is_rep = b in prev_set
            if is_rep:
                repeat_balls.append(b)
            tagged_actual.append({
                "ball": b,
                "hit_w6": b in w6_set,
                "hit_nb3": b in nb_set,
                "is_repeat": is_rep,
                "repeat_streak": st,
                "consec_group": run_id_by_ball.get(b, 0),
                "consec_len": run_len_by_ball.get(b, 1),
                "cnt5": _freq_in_window(ridx, 5, b),
                "cnt10": _freq_in_window(ridx, 10, b),
            })

        odd_cnt = sum(1 for b in actual if b % 2 == 1)
        small_cnt = sum(1 for b in actual if b <= 40)
        rec["draw_morphology"] = {
            "repeat_count": len(repeat_balls),
            "repeat_balls": repeat_balls,
            "max_streak": max((x["repeat_streak"] for x in tagged_actual), default=1),
            "consec_groups": runs,
            "consec_group_count": len(runs),
            "consec_ball_count": sum(len(g) for g in runs),
            "max_consec_len": max((len(g) for g in runs), default=1),
            "odd_even": f"{odd_cnt}:{20 - odd_cnt}",
            "small_big": f"{small_cnt}:{20 - small_cnt}",
            "tagged_actual": tagged_actual,
        }

    # Build recent 5-draw & 8-draw global pattern summary from kl8_rows tail
    tail8 = kl8_rows[-min(len(kl8_rows), recent_window):]
    tail5 = kl8_rows[-min(len(kl8_rows), 5):]
    cnt8 = np.zeros(81, dtype=np.int64)
    cnt5 = np.zeros(81, dtype=np.int64)
    for r in tail8:
        for b in r["numbers"]:
            cnt8[b] += 1
    for r in tail5:
        for b in r["numbers"]:
            cnt5[b] += 1

    last_idx = len(kl8_rows) - 1
    active_streaks = []
    for b in sorted(kl8_rows[last_idx]["numbers"]):
        st = _streak_at(last_idx, b)
        if st >= 2:
            active_streaks.append({
                "ball": int(b),
                "streak": int(st),
                "cnt8": int(cnt8[b]),
                "cnt5": int(cnt5[b]),
            })
    active_streaks.sort(key=lambda x: (-x["streak"], -x["cnt8"], x["ball"]))

    hot8 = []
    for b in range(1, 81):
        if cnt8[b] >= 4:
            hot8.append({
                "ball": int(b),
                "cnt8": int(cnt8[b]),
                "cnt5": int(cnt5[b]),
                "active_streak": int(_streak_at(last_idx, b)) if b in kl8_rows[last_idx]["numbers"] else 0,
            })
    hot8.sort(key=lambda x: (-x["cnt8"], -x["cnt5"], -x["active_streak"], x["ball"]))

    trend5_rows = []
    start5 = max(0, len(kl8_rows) - 5)
    settled_by_p = {str(r["period"]): r for r in settled}
    for idx in range(len(kl8_rows) - 1, start5 - 1, -1):
        row = kl8_rows[idx]
        p = str(row["period"])
        srec = settled_by_p.get(p)
        morph = srec.get("draw_morphology") if srec else None
        if morph is None:
            prev_s = set(kl8_rows[idx - 1]["numbers"]) if idx > 0 else set()
            runs = _group_consecutive_runs(row["numbers"])
            reps = [b for b in sorted(row["numbers"]) if b in prev_s]
            odd_c = sum(1 for b in row["numbers"] if b % 2 == 1)
            sm_c = sum(1 for b in row["numbers"] if b <= 40)
            morph = {
                "repeat_count": len(reps),
                "repeat_balls": reps,
                "consec_groups": runs,
                "consec_group_count": len(runs),
                "consec_ball_count": sum(len(g) for g in runs),
                "odd_even": f"{odd_c}:{20 - odd_c}",
                "small_big": f"{sm_c}:{20 - sm_c}",
                "tagged_actual": [
                    {
                        "ball": b,
                        "hit_w6": False,
                        "hit_nb3": False,
                        "is_repeat": b in prev_s,
                        "repeat_streak": _streak_at(idx, b),
                        "consec_group": 0,
                        "consec_len": 1,
                        "cnt5": _freq_in_window(idx, 5, b),
                        "cnt10": _freq_in_window(idx, 10, b),
                    }
                    for b in sorted(row["numbers"])
                ],
            }
        trend5_rows.append({
            "period": p,
            "date": row["date"],
            "numbers": sorted(row["numbers"]),
            "morphology": morph,
        })

    latest_runs = _group_consecutive_runs(kl8_rows[last_idx]["numbers"])
    return {
        "latest_period": str(kl8_rows[last_idx]["period"]),
        "latest_date": kl8_rows[last_idx]["date"],
        "active_repeat_streaks": active_streaks,
        "hot_balls_8d": hot8[:16],
        "latest_consec_groups": latest_runs,
        "trend5_rows": trend5_rows,
    }


def build_recent_n_summary(settled: list[dict[str, Any]], window: int = 8) -> dict[str, Any]:
    """Summarize the most recent N settled periods (default 8) with per-draw slot & line breakdown."""
    grp = settled[-min(len(settled), window):]
    m = len(grp)
    if m == 0:
        return {"n_draws": 0, "rows": []}

    tot_w6_hits = sum(r["settlement"]["hits"]["wheel6"] for r in grp)
    max_w6_hits = max(r["settlement"]["hits"]["wheel6"] for r in grp)
    ge2_w6 = sum(1 for r in grp if r["settlement"]["hits"]["wheel6"] >= 2)
    ge3_w6 = sum(1 for r in grp if r["settlement"]["hits"]["wheel6"] >= 3)

    dip9_hits_list = [
        r["settlement"]["hits"].get(
            "dipole9_pool",
            len(set(r["tickets"]["dipole9_pool"]) & set(r.get("actual_numbers", []))),
        )
        for r in grp
    ]
    tot_dip9_hits = sum(dip9_hits_list)
    max_dip9_hits = max(dip9_hits_list)

    tot_core3 = sum(r["settlement"]["hits"]["core3_slot"] for r in grp)
    tot_cold2 = sum(r["settlement"]["hits"]["cold2_slot"] for r in grp)
    tot_res1 = sum(r["settlement"]["hits"]["res1_slot"] for r in grp)
    tot_nb3 = sum(r["settlement"]["hits"]["neighbor3_slot"] for r in grp)
    tot_nm = sum(r["settlement"]["hits"]["wheel6_pm1_near_miss_count"] for r in grp)
    tot_miss_w6 = max(sum(6 - r["settlement"]["hits"]["wheel6"] for r in grp), 1)

    p_w6 = sum(r["settlement"]["payouts"]["wheel6_12y"] for r in grp)
    p_dip9 = sum(r["settlement"]["payouts"]["dipole9_12y"] for r in grp)
    p_dip16 = sum(r["settlement"]["payouts"]["dipole9_plus_nb3_16y"] for r in grp)
    p_p3 = sum(r["settlement"]["payouts"]["pick3_2y"] for r in grp)
    p_p4 = sum(r["settlement"]["payouts"]["pick4_2y"] for r in grp)

    any_prize_w6 = sum(1 for r in grp if r["settlement"]["payouts"]["wheel6_12y"] > 0)
    any_prize_dip9 = sum(1 for r in grp if r["settlement"]["payouts"]["dipole9_12y"] > 0)
    any_prize_dip16 = sum(1 for r in grp if r["settlement"]["payouts"]["dipole9_plus_nb3_16y"] > 0)

    def _mean_line(key: str) -> float:
        vals = [r["settlement"].get("line_hits", {}).get(key) for r in grp]
        vals = [v for v in vals if v is not None]
        return round(float(np.mean(vals)), 3) if vals else 0.0

    rows = []
    for r, d9_h in zip(reversed(grp), reversed(dip9_hits_list)):
        aset = set(r.get("actual_numbers", []))
        sls = r["slots"]
        core_set = set(sls["core3"])
        cold_set = set(sls["cold2"])
        res_set = set(sls["residual1"])
        near_set = set(r["settlement"]["hits"]["wheel6_pm1_near_miss_balls"])
        tagged_w6 = []
        for b in r["tickets"]["wheel6"]:
            role = "core" if b in core_set else ("cold" if b in cold_set else "residual")
            tagged_w6.append({
                "ball": b,
                "role": role,
                "hit": b in aset,
                "near_pm1": b in near_set,
            })
        tagged_nb3 = [{"ball": b, "hit": b in aset} for b in sls["neighbor_hedge3"]]
        lh = r["settlement"].get("line_hits", {})
        rows.append({
            "period": r["period"],
            "date": r["date"],
            "record_type": r["record_type"],
            "tagged_wheel6": tagged_w6,
            "tagged_neighbor3": tagged_nb3,
            "hits": {
                "wheel6": r["settlement"]["hits"]["wheel6"],
                "dipole9_pool": d9_h,
                "pick3": r["settlement"]["hits"]["pick3"],
                "pick4": r["settlement"]["hits"]["pick4"],
                "core3": r["settlement"]["hits"]["core3_slot"],
                "cold2": r["settlement"]["hits"]["cold2_slot"],
                "res1": r["settlement"]["hits"]["res1_slot"],
                "neighbor3": r["settlement"]["hits"]["neighbor3_slot"],
                "pm1_near_miss": r["settlement"]["hits"]["wheel6_pm1_near_miss_count"],
                "pm1_balls": r["settlement"]["hits"]["wheel6_pm1_near_miss_balls"],
            },
            "line_hits": {
                "core_fusion_5": lh.get("core_fusion_5", 0),
                "core_fusion_12": lh.get("core_fusion_12", 0),
                "residual_5": lh.get("residual_5", 0),
                "residual_12": lh.get("residual_12", 0),
                "cold_5": lh.get("cold_5", 0),
                "cold_12": lh.get("cold_12", 0),
            },
            "draw_morphology": r.get("draw_morphology", {}),
            "payouts": r["settlement"]["payouts"],
        })

    return {
        "n_draws": m,
        "period_range": f"{grp[0]['period']} — {grp[-1]['period']}",
        "date_range": f"{grp[0]['date']} 至 {grp[-1]['date']}",
        "wheel6": {
            "total_hits": int(tot_w6_hits),
            "mean_hits": round(tot_w6_hits / m, 3),
            "random_baseline": 1.50,
            "max_hits": int(max_w6_hits),
            "ge2_draws": int(ge2_w6),
            "ge3_draws": int(ge3_w6),
            "any_prize_draws": int(any_prize_w6),
            "cost_yuan": 12.0 * m,
            "payout_yuan": float(p_w6),
            "rtp": round(p_w6 / (12.0 * m), 4),
        },
        "dipole9": {
            "total_pool_hits": int(tot_dip9_hits),
            "mean_pool_hits": round(tot_dip9_hits / m, 3),
            "random_baseline": 2.25,
            "max_pool_hits": int(max_dip9_hits),
            "any_prize_draws": int(any_prize_dip9),
            "cost_yuan": 12.0 * m,
            "payout_yuan": float(p_dip9),
            "rtp": round(p_dip9 / (12.0 * m), 4),
        },
        "dipole16": {
            "any_prize_draws": int(any_prize_dip16),
            "cost_yuan": 16.0 * m,
            "payout_yuan": float(p_dip16),
            "rtp": round(p_dip16 / (16.0 * m), 4),
        },
        "pick3_pick4": {
            "pick3_cost_yuan": 2.0 * m,
            "pick3_payout_yuan": float(p_p3),
            "pick3_rtp": round(p_p3 / (2.0 * m), 4),
            "pick4_cost_yuan": 2.0 * m,
            "pick4_payout_yuan": float(p_p4),
            "pick4_rtp": round(p_p4 / (2.0 * m), 4),
        },
        "slots": {
            "core3_total": int(tot_core3),
            "core3_mean": round(tot_core3 / m, 3),
            "cold2_total": int(tot_cold2),
            "cold2_mean": round(tot_cold2 / m, 3),
            "res1_total": int(tot_res1),
            "res1_mean": round(tot_res1 / m, 3),
            "neighbor3_total": int(tot_nb3),
            "neighbor3_mean": round(tot_nb3 / m, 3),
            "pm1_near_miss_total": int(tot_nm),
            "pm1_near_miss_rate": round(tot_nm / tot_miss_w6, 4),
        },
        "line_means": {
            "core_fusion_5": _mean_line("core_fusion_5"),
            "core_fusion_12": _mean_line("core_fusion_12"),
            "data_momentum_5": _mean_line("data_momentum_5"),
            "data_momentum_12": _mean_line("data_momentum_12"),
            "bocpd_regime_5": _mean_line("bocpd_regime_5"),
            "bocpd_regime_12": _mean_line("bocpd_regime_12"),
            "residual_5": _mean_line("residual_5"),
            "residual_12": _mean_line("residual_12"),
            "cold_5": _mean_line("cold_5"),
            "cold_12": _mean_line("cold_12"),
        },
        "rows": rows,
    }


def main() -> None:
    kl8_rows = bootstrap_or_sync_kl8()
    ssq_state = bootstrap_or_sync_ssq()
    series = build_pure_onemaster_series(kl8_rows)
    ledger = merge_and_settle_ledger(series["records"], kl8_rows)

    settled = [r for r in ledger if r["status"] == "settled"]
    pending = [r for r in ledger if r["status"] == "pending"]
    live_target = pending[-1] if pending else ledger[-1]
    draw_patterns = enrich_draw_morphology_and_trend(settled, kl8_rows, recent_window=8)
    reviews = build_semi_monthly_reviews(settled, cycle_len=15)
    recent_8 = build_recent_n_summary(settled, window=8)

    # Aggregate KPIs across recent settled ledger
    m = len(settled)
    tot_w6 = sum(r["settlement"]["payouts"]["wheel6_12y"] for r in settled)
    tot_dip9 = sum(r["settlement"]["payouts"]["dipole9_12y"] for r in settled)
    tot_dip16 = sum(r["settlement"]["payouts"]["dipole9_plus_nb3_16y"] for r in settled)
    tot_p3 = sum(r["settlement"]["payouts"]["pick3_2y"] for r in settled)
    tot_p4 = sum(r["settlement"]["payouts"]["pick4_2y"] for r in settled)

    dashboard = {
        "updated_at_beijing": dt.datetime.now(TZ).isoformat(timespec="seconds"),
        "engine_version": "OneMaster-PureData-v5.0 (AdaptiveFreq + BOCPD + MultiScaleRidge + ResidualDipole9)",
        "latest_settled_kl8": kl8_rows[-1],
        "live_target": live_target,
        "recent_8": recent_8,
        "draw_patterns": draw_patterns,
        "kpi_recent": {
            "n_settled": m,
            "mean_wheel6_hits": round(float(np.mean([r["settlement"]["hits"]["wheel6"] for r in settled])), 3) if m else 0.0,
            "mean_neighbor3_hits": round(float(np.mean([r["settlement"]["hits"]["neighbor3_slot"] for r in settled])), 3) if m else 0.0,
            "wheel6_rtp": round(tot_w6 / (12.0 * m), 4) if m else 0.0,
            "dipole9_rtp": round(tot_dip9 / (12.0 * m), 4) if m else 0.0,
            "dipole9_plus_nb3_rtp": round(tot_dip16 / (16.0 * m), 4) if m else 0.0,
            "pick3_rtp": round(tot_p3 / (2.0 * m), 4) if m else 0.0,
            "pick4_rtp": round(tot_p4 / (2.0 * m), 4) if m else 0.0,
            "dipole9_any_prize_rate": round(float(np.mean([r["settlement"]["payouts"]["dipole9_12y"] > 0 for r in settled])), 4) if m else 0.0,
            "dipole16_any_prize_rate": round(float(np.mean([r["settlement"]["payouts"]["dipole9_plus_nb3_16y"] > 0 for r in settled])), 4) if m else 0.0,
        },
        "ablation_benchmarks": {
            "mingpan_full1318_auc": 0.5000,
            "pure_data_full1318_rtp": 0.5723,
            "with_mingpan_full1318_rtp": 0.4853,
            "dipole9_full1318_rtp": 0.5856,
            "dipole9_2026_rtp": 0.8883,
            "hardcap360_stage_profit_theory": 0.6729,
            "ssq_super_crowd_2026_spearman": 0.5850,
        },
        "semi_monthly_reviews": reviews,
        "recent_ledger": list(reversed(settled[-45:])),
        "ssq": ssq_state,
    }
    DASHBOARD_JSON_PATH.write_text(json.dumps(dashboard, ensure_ascii=False, indent=2, default=int), encoding="utf-8")
    print(f"Synced KL8 through {kl8_rows[-1]['period']} ({kl8_rows[-1]['date']}) | Live target: {live_target['period']} ({live_target['date']}) | Cycles: {len(reviews)}")
    print("Live Dipole-9 Pool:", live_target["tickets"]["dipole9_pool"])
    print("Live Wheel-6:", live_target["tickets"]["wheel6"], "| Neighbor-3 Hedge:", live_target["slots"]["neighbor_hedge3"])


if __name__ == "__main__":
    main()
