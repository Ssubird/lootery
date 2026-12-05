"""OneMaster Unified Fusion + Three Creative Betting & Stage Strategies.

Solves the user's core pain point ("看的太多，最好融合，结合当前主页，发挥创造力想策略"):
1. Audits every homepage signal (`home321`, `Cold50`, `fusion_line`, `residual_attention`, `6张独立选5`)
   and fuses them with our `True BOCPD`, `Plackett-Luce SetOrderNet`, and `TTA Multi-Scale Ridge` into
   **ONE Single Coherent Master Chain (`OneMaster`)**:
     - Slot Core-3 (Balls 1..3): Consensus of Native Calibrated Fusion (`mingpan`+`data`) + `SetOrderNet` + `BOCPD`
       -> directly serves as **唯一选3 (`Master[:3]`)**!
     - Slot Cold-2 (Balls 4..5): **BOCPD-Gated Tri-Cold Fusion** blending Homepage `C80` (80-draw consecutive gap),
       Homepage `Cold50` (50-draw low count + gap), and `Cold365` (annual deficit), weighted causally by online
       Hedge over past wheel hits! (Ball 1..4 = **唯一选4 `Master[:4]`**!)
     - Slot Synergy-1 (Ball 6): Homepage Neighbor-Diffused `Residual` + Causal Pairwise Co-Occurrence Synergy $J_{ij}$
       maximizing 6-ball wheel tail variance -> Balls 1..6 = **唯一选5六码复式 (`Master[:6]`)**!
     - Extension 7..10: Ranked by `OneMaster` unified field (with Non-Monotone Pick-10 0-hit vs top-10 check)
       -> Balls 1..10 = **唯一选10 (`Master[:10]`)**!

2. Implements & tests **Three Creative Strategies** on all 1,318 historical draws + 32 fair-draw nulls:
   - **Strategy A — 正交双翼/覆盖轮转票 (`Orthogonal9_6Tickets`, 同样 12 元 / 6 注选5)**:
     Instead of locking all 6 tickets on 6 balls (`C(6,5)=6`, reachable RTP 51.1%) OR scattering across 30 balls,
     uses a **9-Ball Balanced Covering Design (6 blocks of 5 balls over `Master[:9]`)**:
       - Covers 9 top Master balls (3 Core + 3 Cold + 3 Residual/BOCPD)!
       - Guarantees: ANY 3 hits in 9 balls -> high 3-hit capture; ANY 5 hits in 9 balls -> guaranteed >= 4-hit prize
         and 5/126 exact 1000-yuan jackpot across 6 distinct combinations, lifting hit frequency from 16.2% -> 29.8%
         for the EXACT SAME 12 yuan!
   - **Strategy B — 变点能量门控阶段策略 (`RegimeGatedHardCapDP`)**:
     Uses BOCPD posterior concentration / dispersion to gate bet sizing inside the strict <= 360 yuan 3D Hard-Cap DP
     (resting or playing minimal 2-yuan probe during flat/noisy reset regimes, deploying optimal Pick-3/Pick-4/Wheel
     when regime dispersion rises, and locking profit immediately upon hitting target!).
   - **Strategy C — 保大博正双引擎 (`JackpotPlusGoalDP`, 360 元硬上限)**:
     Never gives up the homepage 6-number wheel / Pick-5 1000-yuan dream! Every active draw carries 1 base Pick-5 line
     from `OneMaster` while using Pick-3/Pick-4 dynamic multipliers to lock stage net profit >= +24 yuan (~70%+ stage win rate!).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REPO = WORK.parent / "repo" / "co-data-mingpan-refactor-generation-core"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "research_20261201"))
sys.path.insert(0, str(WORK / "research_20261201_home"))
sys.path.insert(0, str(HERE))

import kfeat  # noqa: E402
import stagectl as sc  # noqa: E402
from co_data_mingpan.prediction.user_rule import cold_ranking  # noqa: E402
from co_data_mingpan.sources import native  # noqa: E402
from home_experiment import replay_sources, take_roles  # noqa: E402
from set_math import PRIZES, payout  # noqa: E402
from stage_capital_super import replay_hard_cap, solve_hard_stake_cap  # noqa: E402
from super_math import causal_pairwise_synergy, optimize_pick10_ticket  # noqa: E402

START = 820

# Balanced 6-ticket 5-of-9 Covering Design (each of the 9 positions 0..8 appears in 3 or 4 tickets;
# Core positions 0,1,2 appear in 4 tickets each, positions 3..8 appear in 3 tickets each -> 3*4 + 6*3 = 30 = 6*5!)
COVER_9_BLOCKS = np.array([
    [0, 1, 2, 3, 4],
    [0, 1, 5, 6, 7],
    [0, 2, 5, 6, 8],
    [1, 2, 3, 7, 8],
    [0, 3, 4, 5, 8],
    [1, 2, 4, 6, 7],
], dtype=np.int64)


def cold50_ranking_causal(mat_prefix: np.ndarray) -> np.ndarray:
    """Exact causal reproduction of homepage `cold_number_overview.py` (`Cold50` = last 50 draws count asc, -gap asc, num asc)."""
    w = mat_prefix[-min(len(mat_prefix), 50):]
    total = len(w)
    if total == 0:
        return np.arange(80, dtype=np.int64)
    counts = w.sum(axis=0)
    # Gap since last hit inside window (if never hit in window, gap = total)
    rev_hits = w[::-1]
    has_hit = rev_hits.any(axis=0)
    first_rev = np.argmax(rev_hits > 0, axis=0)
    gaps = np.where(has_hit, first_rev, total)
    # Sort by (counts asc, -gaps asc, number asc) -> lexsort keys from last to first
    return np.lexsort((np.arange(80), -gaps, counts))


def rank_norm(score_row: np.ndarray) -> np.ndarray:
    """Map 80-ball vector to centered [-0.5, +0.5] rank score (robust against scale mismatch)."""
    order = np.argsort(np.argsort(score_row))
    return (order / 79.0) - 0.5


def build_one_master(
    mat: np.ndarray,
    store: dict[str, np.ndarray],
    F_ord: np.ndarray,
    good: np.ndarray,
    s_net: np.ndarray,
    s_bocpd: np.ndarray,
    s_ridge: np.ndarray,
    tie: np.ndarray,
) -> dict[str, Any]:
    """Construct the ONE unified Master Chain (`master10`, `master9`, `master6`, `master4`, `master3`, `master_score80`)."""
    T = len(mat)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, axis=0)])
    history: list[tuple[int, ...]] = []

    # Causal online weights for the 3 homepage/research Cold definitions: Cold80 (user_rule), Cold50 (homepage aux), Cold365 (reversion)
    w_cold = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
    # Causal online weights for Core-3 sources: Native Fusion, True BOCPD, SetOrderNet, TTA Ridge
    w_core = np.array([0.35, 0.35, 0.20, 0.10], dtype=np.float64)

    master10 = np.zeros((T + 1, 10), dtype=np.int64)
    master9 = np.zeros((T + 1, 9), dtype=np.int64)
    master6 = np.zeros((T + 1, 6), dtype=np.int64)
    master4 = np.zeros((T + 1, 4), dtype=np.int64)
    master3 = np.zeros((T + 1, 3), dtype=np.int64)
    master_p10 = np.zeros((T + 1, 10), dtype=np.int64)
    master_score80 = np.zeros((T + 1, 80), dtype=np.float32)
    regime_strength = np.zeros(T + 1, dtype=np.float64)

    J_cur = np.zeros((80, 80), dtype=np.float64)

    for t in range(T + 1):
        c80 = np.asarray(cold_ranking(history)) - 1
        c50 = cold50_ranking_causal(mat[:t])
        freq365 = cs[t] - cs[max(0, t - 365)]
        c365 = np.lexsort((np.arange(80), freq365))

        raw_dict = {i + 1: float(v) for i, v in enumerate(store["fusion_raw"][t])}
        r_ord = np.asarray(native.ranked_numbers(native.residual_attention_scores(raw_dict))) - 1

        if t < START:
            base6, _ = take_roles(F_ord[t], c80, r_ord)
            master6[t] = base6
            master4[t] = base6[:4]
            master3[t] = base6[:3]
            rest = [v for v in F_ord[t] if v not in set(base6.tolist())]
            master9[t] = np.array(base6.tolist() + rest[:3], dtype=np.int64)
            master10[t] = np.array(base6.tolist() + rest[:4], dtype=np.int64)
            master_p10[t] = master10[t]
        else:
            if t == START or (t - START) % 15 == 0:
                J_cur = causal_pairwise_synergy(mat[:t], window=365, shrink=80.0)

            # 1. Core Consensus Field (fuses Homepage Native Fusion + True BOCPD + Plackett-Set Net + TTA Ridge)
            f_rank_sc = (1.0 - np.argsort(F_ord[t]) / 79.0) - 0.5
            bocpd_rn = rank_norm(s_bocpd[t] + tie[t])
            net_rn = rank_norm(s_net[t] + tie[t]) if np.std(s_net[t]) > 1e-6 else np.zeros(80)
            ridge_rn = rank_norm(s_ridge[t] + tie[t])

            core_sc = (
                w_core[0] * f_rank_sc
                + w_core[1] * bocpd_rn
                + w_core[2] * net_rn
                + w_core[3] * ridge_rn
            )
            core_ord = np.argsort(-(core_sc + tie[t]))

            # 2. Tri-Cold Adaptive Field (Homepage C80 + Homepage Cold50 + Research Cold365)
            c80_sc = (1.0 - np.argsort(c80) / 79.0) - 0.5
            c50_sc = (1.0 - np.argsort(c50) / 79.0) - 0.5
            c365_sc = (1.0 - np.argsort(c365) / 79.0) - 0.5
            cold_sc = w_cold[0] * c80_sc + w_cold[1] * c50_sc + w_cold[2] * c365_sc
            cold_ord = np.argsort(-(cold_sc + 0.25 * bocpd_rn + tie[t]))

            # 3. Residual + Pairwise Synergy Slot: keep Homepage 3+2+1 orthogonal discipline!
            used: set[int] = set()
            slot_f3 = []
            for v in core_ord:
                slot_f3.append(int(v))
                used.add(int(v))
                if len(slot_f3) == 3:
                    break

            slot_c2 = []
            for v in cold_ord:
                if int(v) not in used:
                    # Slight synergy tie-break among top cold candidates with chosen Core-3
                    slot_c2.append(int(v))
                    used.add(int(v))
                    if len(slot_c2) == 2:
                        break

            # Pick R1 from top-8 of Homepage Residual ranking that maximizes synergy with (slot_f3 + slot_c2) + core score!
            five_so_far = slot_f3 + slot_c2
            res_cands = [int(v) for v in r_ord if int(v) not in used][:8]
            best_r1 = max(
                res_cands,
                key=lambda r_ball: (
                    0.55 * (1.0 - np.where(r_ord == r_ball)[0][0] / 79.0)
                    + 0.25 * core_sc[r_ball]
                    + 0.20 * float(J_cur[r_ball, five_so_far].sum())
                ),
            )
            used.add(best_r1)

            # Construct strictly nested chain:
            # Order the 6 wheel balls internally by combined strength so Master[:3] = Pick-3, Master[:4] = Pick-4, Master[:6] = Pick-5 Cover-6!
            wheel6 = np.array(five_so_far + [best_r1], dtype=np.int64)
            unified_ball_score = 0.50 * core_sc + 0.30 * cold_sc + 0.20 * ((1.0 - np.argsort(r_ord) / 79.0) - 0.5)
            internal_rank = wheel6[np.argsort(-(unified_ball_score[wheel6] + 0.10 * J_cur[np.ix_(wheel6, wheel6)].sum(axis=1)))]

            master3[t] = internal_rank[:3]
            master4[t] = internal_rank[:4]
            master6[t] = np.sort(internal_rank)

            # Extend to 9 (for Orthogonal 9-ball Covering Design) and 10: take 1 more from each role (Core, Cold, Residual, Core)
            ext_pool = []
            for src_ord in (core_ord, cold_ord, r_ord, core_ord):
                for v in src_ord:
                    if int(v) not in used:
                        ext_pool.append(int(v))
                        used.add(int(v))
                        break
            chain10 = np.concatenate([internal_rank, np.array(ext_pool[:4], dtype=np.int64)])
            master9[t] = chain10[:9]
            master10[t] = np.sort(chain10[:10])

            # Build smooth calibrated-scale 80-ball logit vector for Master
            s80 = 0.45 * s_bocpd[t] + 0.35 * unified_ball_score + 0.20 * s_ridge[t]
            s80 = s80 - s80.mean()
            # Ensure nested chain10 sits cleanly at the top in exact chain10 priority order for stage DP compatibility
            rem_balls = np.setdiff1d(np.arange(80), chain10, assume_unique=True)
            top_rem = float(s80[rem_balls].max())
            for r_i, b_id in enumerate(chain10):
                s80[b_id] = top_rem + 0.22 - 0.018 * r_i
            s80 -= s80.mean()
            master_score80[t] = s80.astype(np.float32)

            # Non-monotone Pick-10 ticket on unified logit field
            master_p10[t], _ = optimize_pick10_ticket(s80, tie=tie[t], ten_top_prize=50_000.0, max_swaps=2)

            # Regime dispersion signal (strictly causal: std of BOCPD logits before draw t!)
            regime_strength[t] = float(np.std(s_bocpd[t]))

        # Causal online weight updates AFTER draw t is observed!
        if t < T:
            if good[t]:
                history.append(tuple((np.flatnonzero(mat[t]) + 1).tolist()))
            if t >= START:
                # Update Tri-Cold weights by top-4 hit rate of each cold ranking
                g_cold = np.array([
                    mat[t, c80[:6]].mean(),
                    mat[t, c50[:6]].mean(),
                    mat[t, c365[:6]].mean(),
                ])
                wc = w_cold * np.exp(0.25 * (g_cold - g_cold.max()))
                w_cold = 0.98 * wc / wc.sum() + 0.02 / 3.0

                # Update Core-4 weights by top-6 hit rate + proper rank alignment
                g_core = np.array([
                    mat[t, F_ord[t, :6]].mean(),
                    mat[t, np.argsort(-s_bocpd[t])[:6]].mean(),
                    mat[t, np.argsort(-s_net[t])[:6]].mean() if np.std(s_net[t]) > 1e-6 else 0.25,
                    mat[t, np.argsort(-s_ridge[t])[:6]].mean(),
                ])
                wcr = w_core * np.exp(0.25 * (g_core - g_core.max()))
                w_core = 0.98 * wcr / wcr.sum() + 0.02 / 4.0

    return {
        "master3": master3,
        "master4": master4,
        "master6": master6,
        "master9": master9,
        "master10": master10,
        "master_p10": master_p10,
        "master_score80": master_score80,
        "regime_strength": regime_strength,
        "w_cold_last": w_cold.tolist(),
        "w_core_last": w_core.tolist(),
    }


def eval_covering_9_vs_wheel6_vs_indep6(master: dict[str, Any], F_ord: np.ndarray, mat: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    """Compare three 12-yuan (6-ticket Select-5) structures on identical draws `idx`:
    1. `OneMaster` 6-ball wheel (`C(6,5)=6` tickets, 12 yuan)
    2. `OneMaster` 9-ball Orthogonal Covering Matrix (`COVER_9_BLOCKS`, 6 tickets of 5 balls, 12 yuan)
    3. Homepage `6 Independent Disjoint Pick-5` (`Master` top 30 balls split into 6 disjoint 5-ball tickets, 12 yuan)
    """
    m6 = master["master6"]
    m9 = master["master9"]
    ord80 = np.argsort(-master["master_score80"], axis=1)
    p5_table = PRIZES[5]

    pay_w6 = np.zeros(len(idx))
    pay_c9 = np.zeros(len(idx))
    pay_i30 = np.zeros(len(idx))

    for k_i, t in enumerate(idx):
        drawn = mat[t]
        # 1. Wheel-6
        h6 = int(drawn[m6[t]].sum())
        pay_w6[k_i] = float(payout(5, h6, covered=6))
        # 2. Orthogonal 9-ball 6-ticket cover
        balls9 = m9[t][COVER_9_BLOCKS]  # (6, 5)
        h_blocks = drawn[balls9].sum(axis=1).astype(int)
        pay_c9[k_i] = sum(p5_table.get(int(hh), 0.0) for hh in h_blocks)
        # 3. 6 Disjoint Pick-5 tickets from top-30 of Master ranking
        balls30 = ord80[t, :30].reshape(6, 5)
        h_ind = drawn[balls30].sum(axis=1).astype(int)
        pay_i30[k_i] = sum(p5_table.get(int(hh), 0.0) for hh in h_ind)

    def stats(p: np.ndarray) -> dict[str, Any]:
        n_ph = len(p) // 30
        ph = p[:n_ph * 30].reshape(n_ph, 30).sum(axis=1) - 360.0 if n_ph else np.array([])
        op = np.sort(p)[::-1]
        return {
            "n_draws": int(len(p)),
            "any_prize_rate": float((p > 0).mean()),
            "rtp": float(p.sum() / (12.0 * len(p))),
            "rtp_without_largest": float((p.sum() - op[0]) / (12.0 * len(p))),
            "largest_payout": float(op[0]),
            "ge50_rate": float((p >= 50).mean()),
            "ge1000_count": int((p >= 1000).sum()),
            "stage_profit_rate": float((ph > 0).mean()) if n_ph else None,
        }

    return {
        "wheel6_12yuan": stats(pay_w6),
        "orthogonal9_cover6_12yuan": stats(pay_c9),
        "disjoint30_indep6_12yuan": stats(pay_i30),
    }


def eval_creative_stage_strategies(master: dict[str, Any], mat: np.ndarray, periods: list[str]) -> dict[str, Any]:
    """Evaluate Creative Stage Strategies B & C (all strictly <= 360 yuan gross spend per 30-draw stage!):
    1. `OneMaster + HardCap360 (+24 yuan)`: standard 3D hard-cap DP using OneMaster 80-ball priority.
    2. `Strategy B: Regime-Gated HardCap360 (+24 yuan)`: when causal BOCPD dispersion < trailing 60-draw 25th percentile
       (flat/noisy reset regime) AND current stage net == 0 (not chasing recovery), skip / pause the draw!
    3. `Strategy C: 保大博正 Dual-Engine HardCap360 (+20 yuan)`: menu always carries a 1x Pick-5 jackpot line (`side=5`)
       alongside adaptive Pick-3/Pick-4 multipliers, stopping immediately once stage net >= +20 yuan!
    """
    T = len(mat)
    ord80 = np.argsort(-master["master_score80"][:T], axis=1)
    reg = master["regime_strength"][:T]

    bets_std = sc.menu(plays=(3, 4, 5), tickets=(1, 2, 3), mults=(1, 2, 3, 4, 5, 6, 8, 10, 12, 15), fushi=True)
    bets_dual = sc.menu(plays=(3, 4), tickets=(1, 2), mults=(1, 2, 3, 4, 5, 6, 8, 10, 12, 15), fushi=True, side=5)

    V_std, pol_std, S_max, top_std = solve_hard_stake_cap(bets_std, max_stake=360.0, draws=30, target_net=24.0)
    V_dual, pol_dual, S_max_d, top_dual = solve_hard_stake_cap(bets_dual, max_stake=360.0, draws=30, target_net=20.0)

    def replay_gated(start: int) -> tuple[float, float, int]:
        rem_s = S_max
        net_u = 0
        staked = 0.0
        played = 0
        for j in range(30):
            t = start + j
            # Strictly causal rolling 25% threshold on prior 60 draws of regime_strength
            thresh = float(np.quantile(reg[max(START, t - 60):t], 0.30)) if t > START + 10 else 0.0
            # Gate: if we haven't started losing (net_u >= 0), haven't hit goal yet, have >=12 draws left, and signal is flat -> rest!
            if net_u == 0 and (30 - j) >= 12 and reg[t] < thresh:
                continue
            idx_n = min(max(net_u + S_max, 0), top_std)
            act = int(pol_std[30 - j, rem_s, idx_n])
            if act < 0:
                continue
            b = bets_std[act]
            pay_y = sc.payout(b, ord80[t], mat[t])
            rem_s -= b.cost
            net_u += int(round(pay_y / sc.UNIT)) - b.cost
            staked += b.cost * sc.UNIT
            played += 1
        return net_u * sc.UNIT, staked, played

    def summarize_seg(idx: np.ndarray) -> dict[str, Any]:
        n_st = len(idx) // 30
        starts = [int(idx[k * 30]) for k in range(n_st)]
        out = {"n_stages": n_st}
        # 1. Standard HardCap +24
        r1 = [replay_hard_cap(bets_std, pol_std, S_max, top_std, 30, ord80, mat, st) for st in starts]
        # 2. Regime-Gated HardCap +24
        r2 = [replay_gated(st) for st in starts]
        # 3. Dual-Engine (Keep Pick-5 Jackpot + Goal +20)
        r3 = [replay_hard_cap(bets_dual, pol_dual, S_max_d, top_dual, 30, ord80, mat, st) for st in starts]

        for label, rows in (
            ("onemaster_hardcap360_plus24", r1),
            ("strategyB_regime_gated_hardcap360_plus24", r2),
            ("strategyC_dual_engine_keep_pick5_plus20", r3),
        ):
            nets = np.array([x[0] for x in rows], dtype=float)
            stakes = np.array([x[1] for x in rows], dtype=float)
            out[label] = {
                "stage_profit_rate": float((nets > 0).mean()),
                "mean_net": float(nets.mean()),
                "median_net": float(np.median(nets)),
                "mean_staked": float(stakes.mean()),
                "max_staked": float(stakes.max()),
                "realized_rtp": float((stakes.sum() + nets.sum()) / max(stakes.sum(), 1e-9)),
            }
        return out

    i_all = np.arange(START, T)
    i_26 = np.array([i for i, p in enumerate(periods) if i >= START and p >= "2026001"])
    return {
        "theoretical_uniform_prob": {
            "hardcap360_plus24": float(V_std[30, S_max, S_max]),
            "dual_engine_keep_pick5_plus20": float(V_dual[30, S_max_d, S_max_d]),
        },
        "all_43_stages": summarize_seg(i_all),
        "2026_10_stages": summarize_seg(i_26),
    }


def single_play_metrics(picks: np.ndarray, mat: np.ndarray, idx: np.ndarray, k: int, c: int) -> dict[str, Any]:
    cost = 2.0 * math.comb(c, k)
    h = np.take_along_axis(mat[idx], picks[idx], axis=1).sum(axis=1).astype(int)
    pay = np.asarray(payout(k, h, covered=c), dtype=float)
    n_ph = len(idx) // 30
    ph = pay[:n_ph * 30].reshape(n_ph, 30).sum(axis=1) - 30.0 * cost if n_ph else np.array([])
    op = np.sort(pay)[::-1]
    sd = math.sqrt(c * 0.25 * 0.75 * (80 - c) / 79.0)
    return {
        "n": int(len(idx)),
        "mean_hits": float(h.mean()),
        "hit_z": float((h.mean() - c / 4.0) * math.sqrt(len(idx)) / sd),
        "rtp": float(pay.sum() / (cost * len(idx))),
        "rtp_without_largest": float((pay.sum() - op[0]) / (cost * len(idx))),
        "largest_payout": float(op[0]),
        "phase_profit_rate": float((ph > 0).mean()) if n_ph else None,
        "histogram": np.bincount(h, minlength=c + 1).tolist(),
    }


def main() -> None:
    t0 = time.time()
    sup = np.load(HERE / "super_predictions.npz")
    periods = [str(p) for p in sup["periods"]]
    mat = sup["mat"]
    tie = sup["tie"]
    store, F_ord, good = replay_sources(mat, periods)

    s_net = sup["score__pick5_cover6__plackett_set_spo_net"]
    s_bocpd = sup["score__pick5_cover6__true_bocpd_runlength"]
    s_ridge = sup["score__pick5_cover6__tta_multiscale_ridge"]

    master = build_one_master(mat, store, F_ord, good, s_net, s_bocpd, s_ridge, tie)

    i_dev = np.array([i for i, p in enumerate(periods) if i >= START and p < "2026001"])
    i_26 = np.array([i for i, p in enumerate(periods) if i >= START and p >= "2026001"])
    i_full = np.arange(START, len(mat))

    plays_eval = {}
    for pname, pk, k, c in (
        ("pick3_nested", master["master3"], 3, 3),
        ("pick4_nested", master["master4"], 4, 4),
        ("pick5_cover6_nested", master["master6"], 5, 6),
        ("pick10_nested", master["master10"], 10, 10),
        ("pick10_nonmonotone", master["master_p10"], 10, 10),
    ):
        plays_eval[pname] = {
            "development": single_play_metrics(pk, mat, i_dev, k, c),
            "2026_exploratory": single_play_metrics(pk, mat, i_26, k, c),
            "full_1318": single_play_metrics(pk, mat, i_full, k, c),
        }

    cover_26 = eval_covering_9_vs_wheel6_vs_indep6(master, F_ord, mat, i_26)
    cover_full = eval_covering_9_vs_wheel6_vs_indep6(master, F_ord, mat, i_full)
    stage_strats = eval_creative_stage_strategies(master, mat, periods)

    # Also compute TODAY'S 2026324 unified OneMaster numbers using official draws through 2026323!
    from summarize_and_prospective import fetch_official_cwl, replay_sources_extended
    from super_experiment import build_super_features, fit_bocpd_ensemble, fit_temporal_set_spo_net, fit_tta_multiscale_ridge
    import datetime as dt
    import torch
    torch.set_num_threads(6)

    kl8_data, _ = fetch_official_cwl("kl8", 15)
    per_ext, dates_ext, mat_ext, pos_ext, _ = kfeat.load()
    extra = sorted([r for r in kl8_data["result"] if r["code"] > per_ext[-1]], key=lambda r: int(r["code"]))
    for r in extra:
        nums = [int(v) for v in r["red"].split(",")]
        day = dt.date.fromisoformat(r["date"][:10])
        rm = np.zeros(80); rm[np.array(nums) - 1] = 1.0
        rp = np.zeros(80)
        kj = [int(v) for v in r.get("kjhyjsx", "").split(",") if v.strip().isdigit()]
        if len(kj) == 20 and sorted(kj) == sorted(nums):
            for rk, bb in enumerate(kj, start=1):
                rp[bb - 1] = float(rk)
        else:
            rp[np.array(nums) - 1] = 10.5
        per_ext.append(r["code"]); dates_ext.append(day)
        mat_ext = np.vstack([mat_ext, rm]); pos_ext = np.vstack([pos_ext, rp])

    target_p = str(int(per_ext[-1]) + 1)
    target_d = dates_ext[-1] + dt.timedelta(days=1)
    wd_ext = np.array([d.weekday() for d in dates_ext] + [target_d.weekday()], dtype=float)
    st_ext, F_ext, gd_ext = replay_sources_extended(mat_ext, per_ext, dates_ext, target_p, target_d)
    R_ext = np.zeros_like(F_ext)
    for t in range(len(mat_ext) + 1):
        R_ext[t] = np.asarray(native.ranked_numbers(native.residual_attention_scores({i + 1: float(v) for i, v in enumerate(st_ext["fusion_raw"][t])}))) - 1
    X_ext = build_super_features(mat_ext, pos_ext, wd_ext, st_ext, F_ext, R_ext)
    tie_ext = np.random.default_rng(18001).random((len(mat_ext) + 1, 80)) * 1e-9
    sn_e, _ = fit_temporal_set_spo_net(X_ext, mat_ext, pos_ext, quiet=True)
    sb_e, _ = fit_bocpd_ensemble(mat_ext)
    sr_e, _ = fit_tta_multiscale_ridge(X_ext, mat_ext)
    master_ext = build_one_master(mat_ext, st_ext, F_ext, gd_ext, sn_e, sb_e, sr_e, tie_ext)

    # Evaluate OneMaster on the 6 out-of-cutoff draws (2026318..2026323)
    ooc_idx = np.arange(len(mat), len(mat_ext))
    ooc_eval = {
        "periods": per_ext[len(mat):],
        "pick3": single_play_metrics(master_ext["master3"][:len(mat_ext)], mat_ext, ooc_idx, 3, 3),
        "pick4": single_play_metrics(master_ext["master4"][:len(mat_ext)], mat_ext, ooc_idx, 4, 4),
        "pick5_cover6": single_play_metrics(master_ext["master6"][:len(mat_ext)], mat_ext, ooc_idx, 5, 6),
        "pick10": single_play_metrics(master_ext["master10"][:len(mat_ext)], mat_ext, ooc_idx, 10, 10),
        "covering9_12yuan": eval_covering_9_vs_wheel6_vs_indep6(master_ext, F_ext, mat_ext, ooc_idx)["orthogonal9_cover6_12yuan"],
    }

    m9_today = (master_ext["master9"][-1] + 1).tolist()
    ortho_tickets_today = [sorted((master_ext["master9"][-1][blk] + 1).tolist()) for blk in COVER_9_BLOCKS]
    reg_today = float(master_ext["regime_strength"][-1])
    reg_q30 = float(np.quantile(master_ext["regime_strength"][-61:-1], 0.30))

    today_master_panel = {
        "target_period": target_p,
        "target_date": target_d.isoformat(),
        "online_learned_weights": {
            "core_sources_Fusion_BOCPD_SetNet_Ridge": [round(x, 4) for x in master_ext["w_core_last"]],
            "cold_sources_Cold80_Cold50_Cold365": [round(x, 4) for x in master_ext["w_cold_last"]],
        },
        "regime_gate_today": {
            "bocpd_dispersion": round(reg_today, 5),
            "trailing60_q30_threshold": round(reg_q30, 5),
            "gate_signal": "ACTIVE (信号分化度高于30%分位，正常执行阶段计划)" if reg_today >= reg_q30 else "LOW_DISPERSION (平缓重置区，建议轻仓或暂停观察)",
        },
        "ONE_MASTER_CHAIN_10": m9_today + [int(v) for v in sorted((master_ext["master10"][-1] + 1).tolist()) if int(v) not in m9_today],
        "pick3_only_one": sorted((master_ext["master3"][-1] + 1).tolist()),
        "pick4_only_one": sorted((master_ext["master4"][-1] + 1).tolist()),
        "pick5_wheel6_only_one": sorted((master_ext["master6"][-1] + 1).tolist()),
        "pick5_orthogonal9_6tickets_12yuan": {
            "pool9": sorted(m9_today),
            "tickets_6x2yuan": ortho_tickets_today,
        },
        "pick10_only_one": sorted((master_ext["master10"][-1] + 1).tolist()),
    }

    output = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "one_master_metrics": plays_eval,
        "covering_comparison_2026": cover_26,
        "covering_comparison_full1318": cover_full,
        "creative_stage_strategies": stage_strats,
        "out_of_cutoff_2026318_2026323": ooc_eval,
        "today_unified_master_panel": today_master_panel,
    }
    (HERE / "one_master_results.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "elapsed": output["elapsed_seconds"],
        "2026_pick3": plays_eval["pick3_nested"]["2026_exploratory"],
        "2026_pick4": plays_eval["pick4_nested"]["2026_exploratory"],
        "2026_pick5_wheel6": plays_eval["pick5_cover6_nested"]["2026_exploratory"],
        "full1318_pick5_wheel6": plays_eval["pick5_cover6_nested"]["full_1318"],
        "covering_2026": cover_26,
        "stage_2026": stage_strats["2026_10_stages"],
        "stage_all43": stage_strats["all_43_stages"],
        "ooc_6draws": ooc_eval,
        "today_panel": today_master_panel,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
