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


def pure_data_momentum_scores(mat: np.ndarray) -> np.ndarray:
    """Replicate native data_line (120-draw frequency + 0.5 * 24-draw linear momentum) causally in pure NumPy."""
    T = len(mat)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, axis=0)])
    out = np.zeros((T + 1, 80), dtype=np.float64)
    w24 = np.arange(1, 25, dtype=np.float64)
    w24 = w24 / w24.sum()
    for t in range(25, T + 1):
        f120 = (cs[t] - cs[max(0, t - 120)]) / min(t, 120)
        m24 = w24 @ mat[t - 24:t]
        s = f120 + 0.5 * m24
        out[t] = s - s.mean()
    return out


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


def cold_rankings_at(mat_prefix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (Cold80_gap, Cold50_lowcount, Cold365_lowfreq) 0-based orderings strictly before draw t."""
    n = len(mat_prefix)
    # 1. Cold80: longest consecutive omission up to 80 draws
    w80 = mat_prefix[-min(n, 80):]
    rev80 = w80[::-1]
    has80 = rev80.any(axis=0)
    gap80 = np.where(has80, np.argmax(rev80 > 0, axis=0), len(w80))
    c80 = np.lexsort((np.arange(80), -gap80))
    # 2. Cold50: lowest count in last 50 draws, tie-break by longest gap
    w50 = mat_prefix[-min(n, 50):]
    cnt50 = w50.sum(axis=0)
    rev50 = w50[::-1]
    has50 = rev50.any(axis=0)
    gap50 = np.where(has50, np.argmax(rev50 > 0, axis=0), len(w50))
    c50 = np.lexsort((np.arange(80), -gap50, cnt50))
    # 3. Cold365: lowest count in last 365 draws
    w365 = mat_prefix[-min(n, 365):]
    c365 = np.lexsort((np.arange(80), w365.sum(axis=0)))
    return c80, c50, c365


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

    w_core = np.array([0.30, 0.45, 0.25], dtype=np.float64)  # Data, BOCPD, MultiScaleRidge
    w_cold = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)  # Cold80, Cold50, Cold365

    records: list[dict[str, Any]] = []
    J_cur = np.zeros((80, 80))
    disp_hist = np.std(s_bocpd, axis=1)

    eval_from = max(start, T - 60)  # Produce rich 60-draw recent history + live target!
    for t in range(start, T + 1):
        c80, c50, c365 = cold_rankings_at(mat[:t])
        if t == start or (t - start) % 15 == 0:
            J_cur = pairwise_synergy(mat[:t])

        d_rn = rank_norm(s_data[t] + tie[t])
        b_rn = rank_norm(s_bocpd[t] + tie[t])
        r_rn = rank_norm(s_ridge[t] + tie[t])
        core_sc = w_core[0] * d_rn + w_core[1] * b_rn + w_core[2] * r_rn
        core_ord = np.argsort(-(core_sc + tie[t]))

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
        uni = 0.50 * core_sc + 0.30 * cold_sc + 0.20 * rank_norm(res_sc)
        internal = wheel6[np.argsort(-(uni[wheel6] + 0.10 * J_cur[np.ix_(wheel6, wheel6)].sum(axis=1)))]

        # Directional ±1 Neighbor Hedge selection
        nb_cands = []
        seen_nb = set(internal.tolist())
        for b in internal:
            for delta in (-1, 1):
                nb = int(b) + delta
                if 0 <= nb < 80 and nb not in seen_nb:
                    seen_nb.add(nb)
                    nb_val = float(0.45 * core_sc[nb] + 0.35 * cold_sc[nb] + 0.20 * J_cur[nb, internal].mean())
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

                rec["actual_numbers"] = actual
                rec["actual_order"] = kl8_rows[t]["order"]
                rec["settlement"] = {
                    "hits": {
                        "pick3": h_p3, "pick4": h_p4, "wheel6": h_w6, "pick10": h_p10,
                        "core3_slot": h_core3, "cold2_slot": h_cold2, "res1_slot": h_res1, "neighbor3_slot": h_nb3,
                        "wheel6_pm1_near_miss_count": len(near_hits),
                        "wheel6_pm1_near_miss_balls": near_hits,
                    },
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

        # Causal online weight update after draw t
        if t < T:
            g_cold = np.array([mat[t, c80[:6]].mean(), mat[t, c50[:6]].mean(), mat[t, c365[:6]].mean()])
            wc = w_cold * np.exp(0.25 * (g_cold - g_cold.max()))
            w_cold = 0.98 * wc / wc.sum() + 0.02 / 3.0

            g_core = np.array([
                mat[t, np.argsort(-s_data[t])[:6]].mean(),
                mat[t, np.argsort(-s_bocpd[t])[:6]].mean(),
                mat[t, np.argsort(-s_ridge[t])[:6]].mean(),
            ])
            wcr = w_core * np.exp(0.25 * (g_core - g_core.max()))
            w_core = 0.98 * wcr / wcr.sum() + 0.02 / 3.0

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
            # Never overwrite a frozen prospective forecast's tickets; only settle it once draw lands!
            if existing[p]["status"] == "pending" and p in actual_by_p:
                row = actual_by_p[p]
                aset = set(row["numbers"])
                tks = existing[p]["tickets"]
                sls = existing[p]["slots"]
                h_p3 = len(set(tks["pick3"]) & aset)
                h_p4 = len(set(tks["pick4"]) & aset)
                h_w6 = len(set(tks["wheel6"]) & aset)
                h_p10 = len(set(tks["pick10"]) & aset)
                missed_w6 = [b for b in tks["wheel6"] if b not in aset]
                near_hits = [b for b in missed_w6 if ((b - 1) in aset or (b + 1) in aset)]
                pay_dip9 = sum(PRIZES[5].get(len(set(tk) & aset), 0.0) for tk in tks["dipole9_tickets_6x2y"])
                pay_nb_p3 = sum(PRIZES[3].get(len(set(tk) & aset), 0.0) for tk in tks["neighbor_pick3_hedge"])
                existing[p]["status"] = "settled"
                existing[p]["actual_numbers"] = row["numbers"]
                existing[p]["actual_order"] = row["order"]
                existing[p]["settlement"] = {
                    "hits": {
                        "pick3": h_p3, "pick4": h_p4, "wheel6": h_w6, "pick10": h_p10,
                        "core3_slot": len(set(sls["core3"]) & aset),
                        "cold2_slot": len(set(sls["cold2"]) & aset),
                        "res1_slot": len(set(sls["residual1"]) & aset),
                        "neighbor3_slot": len(set(sls["neighbor_hedge3"]) & aset),
                        "wheel6_pm1_near_miss_count": len(near_hits),
                        "wheel6_pm1_near_miss_balls": near_hits,
                    },
                    "payouts": {
                        "pick3_2y": PRIZES[3].get(h_p3, 0.0),
                        "pick4_2y": PRIZES[4].get(h_p4, 0.0),
                        "wheel6_12y": wheel_payout(5, h_w6, 6),
                        "dipole9_12y": pay_dip9,
                        "dipole9_plus_nb3_16y": pay_dip9 + pay_nb_p3,
                        "pick10_2y": PRIZES[10].get(h_p10, 0.0),
                    },
                }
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


def main() -> None:
    kl8_rows = bootstrap_or_sync_kl8()
    ssq_state = bootstrap_or_sync_ssq()
    series = build_pure_onemaster_series(kl8_rows)
    ledger = merge_and_settle_ledger(series["records"], kl8_rows)

    settled = [r for r in ledger if r["status"] == "settled"]
    pending = [r for r in ledger if r["status"] == "pending"]
    live_target = pending[-1] if pending else ledger[-1]
    reviews = build_semi_monthly_reviews(settled, cycle_len=15)

    # Aggregate KPIs across recent settled ledger
    m = len(settled)
    tot_w6 = sum(r["settlement"]["payouts"]["wheel6_12y"] for r in settled)
    tot_dip9 = sum(r["settlement"]["payouts"]["dipole9_12y"] for r in settled)
    tot_dip16 = sum(r["settlement"]["payouts"]["dipole9_plus_nb3_16y"] for r in settled)
    tot_p3 = sum(r["settlement"]["payouts"]["pick3_2y"] for r in settled)
    tot_p4 = sum(r["settlement"]["payouts"]["pick4_2y"] for r in settled)

    dashboard = {
        "updated_at_beijing": dt.datetime.now(TZ).isoformat(timespec="seconds"),
        "engine_version": "OneMaster-PureData-v4.0 (Zero-Mingpan + BOCPD + Dipole9-Hedge)",
        "latest_settled_kl8": kl8_rows[-1],
        "live_target": live_target,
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
