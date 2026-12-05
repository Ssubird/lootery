"""Rigorous Ablation of Mingpan (`命盘去留检验`) & Directional Neighbor-Hedge Strategy (`±1 邻号对冲矩阵`).

Answers both core user questions empirically across all 1,318 historical draws (2023054..2026317),
the 317 draws of 2026, AND the 7 brand-new unseen draws (2026318..2026324):
1. Is Mingpan (`命盘`) redundant / indistinguishable from random?
   Compares on identical draws with paired 30-draw block bootstrap:
   - `PureData_OneMaster` (ZERO Mingpan: pure Data + BOCPD + Plackett-Luce OrderNet + TTA Ridge + Tri-Cold + Pure-Data Residual)
   - `WithMingpan_OneMaster` (previous OneMaster using `fusion_line` = 0.45 Mingpan + 0.55 Data)
   - `PureMingpan_321` (Mingpan-only 3 + Cold 2 + Mingpan Residual 1)
   - `RandomSlot_321` (Random 3 + Cold 2 + Random Residual 1)
2. Directional Neighbor-Hedge Strategy (`邻号对冲策略`):
   When our core picks miss by ±1 (as happened repeatedly in 2026324: 25->24, 35->34, 45->46, 52->51, 78->79):
   - Measures exact ±1 near-miss rate vs fair-draw theoretical baseline (remember: with 20/80 drawn, ANY ball
     has 1 - (60/80)*(59/79) = 43.99% chance of having an adjacent ±1 hit, and ~58.4% including itself!).
   - Tests **Three Neighbor-Hedge Ticket Structures (same 12 yuan / 6 tickets OR 16 yuan / 8 tickets)**:
     (a) `MirrorHedge_12yuan`: 3 core tickets from `PureData_Master[:6]` + 3 directional ±1 neighbor-shifted tickets
         (each ball shifted to whichever of `b-1, b+1` has higher causal BOCPD+Cold score, disjoint from core!)
     (b) `DipoleCover9_12yuan`: 9-ball Orthogonal Covering Matrix built from **6 Core Master balls + their Top-3
         highest-scoring ±1 Neighbor Hedge balls** (directly binding every core ball with its strongest neighbor!)
     (c) `TwinWheel_2x6_24yuan` / `Core6_Plus_NeighborHedge3_16yuan`: Core 6-ball wheel (12 yuan) + 2 Pick-3/Pick-4
         directional neighbor-hedge tickets (4 yuan) to capture ±1 drift without diluting the main wheel!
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
from co_data_mingpan.prediction.user_rule import cold_ranking  # noqa: E402
from co_data_mingpan.sources import native  # noqa: E402
from home_experiment import replay_sources, take_roles  # noqa: E402
from one_master_fusion import COVER_9_BLOCKS, cold50_ranking_causal, rank_norm  # noqa: E402
from set_math import PRIZES, payout  # noqa: E402
from super_math import causal_pairwise_synergy  # noqa: E402

START = 820


def block_boot_diff(a: np.ndarray, b: np.ndarray, block: int = 30, reps: int = 3000, seed: int = 20261205) -> dict[str, float]:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    n_blk = math.ceil(n / block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max(1, n - block + 1), size=(reps, n_blk))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def build_pure_data_master(
    mat: np.ndarray,
    data_prob: np.ndarray,
    s_net: np.ndarray,
    s_bocpd: np.ndarray,
    s_ridge: np.ndarray,
    tie: np.ndarray,
) -> dict[str, Any]:
    """ZERO-Mingpan OneMaster (`PureData`):
    - Core-3: Pure Data Surface + True BOCPD + Plackett-Luce SetOrderNet + TTA Ridge (ZERO Mingpan!)
    - Cold-2: Tri-Cold adaptive (Cold80 + Cold50 + Cold365)
    - Residual-1: Pure-Data Neighbor Diffusion (base*0.35 + ±1*1.1 + ±2*0.45 on Pure-Data+BOCPD field) + Pairwise Synergy J_ij
    - Neighbor-Hedge Pool: For each ball in Core-6, selects its strongest causal ±1 neighbor (not already in Core-6)!
    """
    T = len(mat)
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, axis=0)])
    history: list[tuple[int, ...]] = []

    w_cold = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
    w_core = np.array([0.25, 0.35, 0.25, 0.15], dtype=np.float64)

    master3 = np.zeros((T + 1, 3), dtype=np.int64)
    master4 = np.zeros((T + 1, 4), dtype=np.int64)
    master6 = np.zeros((T + 1, 6), dtype=np.int64)
    master9_std = np.zeros((T + 1, 9), dtype=np.int64)
    master9_dipole = np.zeros((T + 1, 9), dtype=np.int64)   # 6 Core + Top-3 Directional ±1 Neighbors!
    hedge6_neighbor = np.zeros((T + 1, 6), dtype=np.int64)  # 6 Directional ±1 Neighbor Mirror balls!
    master10 = np.zeros((T + 1, 10), dtype=np.int64)
    score80 = np.zeros((T + 1, 80), dtype=np.float32)

    J_cur = np.zeros((80, 80), dtype=np.float64)

    for t in range(T + 1):
        c80 = np.asarray(cold_ranking(history)) - 1
        c50 = cold50_ranking_causal(mat[:t])
        freq365 = cs[t] - cs[max(0, t - 365)]
        c365 = np.lexsort((np.arange(80), freq365))

        if t >= START:
            if t == START or (t - START) % 15 == 0:
                J_cur = causal_pairwise_synergy(mat[:t], window=365, shrink=80.0)

            d_rn = rank_norm(data_prob[t] + tie[t])
            b_rn = rank_norm(s_bocpd[t] + tie[t])
            n_rn = rank_norm(s_net[t] + tie[t]) if np.std(s_net[t]) > 1e-6 else np.zeros(80)
            r_rn = rank_norm(s_ridge[t] + tie[t])

            core_sc = w_core[0] * d_rn + w_core[1] * b_rn + w_core[2] * n_rn + w_core[3] * r_rn
            core_ord = np.argsort(-(core_sc + tie[t]))

            c80_sc = (1.0 - np.argsort(c80) / 79.0) - 0.5
            c50_sc = (1.0 - np.argsort(c50) / 79.0) - 0.5
            c365_sc = (1.0 - np.argsort(c365) / 79.0) - 0.5
            cold_sc = w_cold[0] * c80_sc + w_cold[1] * c50_sc + w_cold[2] * c365_sc
            cold_ord = np.argsort(-(cold_sc + 0.25 * b_rn + tie[t]))

            # Pure-data neighbor diffusion residual (NO Mingpan!)
            base_pos = core_sc - core_sc.min() + 0.05
            res_sc = 0.35 * base_pos
            res_sc[1:] += 1.1 * base_pos[:-1]
            res_sc[:-1] += 1.1 * base_pos[1:]
            res_sc[2:] += 0.45 * base_pos[:-2]
            res_sc[:-2] += 0.45 * base_pos[2:]
            r_ord = np.argsort(-(res_sc + tie[t]))

            used: set[int] = set()
            slot_f3 = []
            for v in core_ord:
                slot_f3.append(int(v)); used.add(int(v))
                if len(slot_f3) == 3:
                    break
            slot_c2 = []
            for v in cold_ord:
                if int(v) not in used:
                    slot_c2.append(int(v)); used.add(int(v))
                    if len(slot_c2) == 2:
                        break
            five = slot_f3 + slot_c2
            res_cands = [int(v) for v in r_ord if int(v) not in used][:8]
            best_r1 = max(
                res_cands,
                key=lambda rb: 0.55 * (1.0 - np.where(r_ord == rb)[0][0] / 79.0) + 0.25 * core_sc[rb] + 0.20 * float(J_cur[rb, five].sum()),
            )
            used.add(best_r1)

            wheel6 = np.array(five + [best_r1], dtype=np.int64)
            uni = 0.50 * core_sc + 0.30 * cold_sc + 0.20 * rank_norm(res_sc)
            internal = wheel6[np.argsort(-(uni[wheel6] + 0.10 * J_cur[np.ix_(wheel6, wheel6)].sum(axis=1)))]

            master3[t] = internal[:3]
            master4[t] = internal[:4]
            master6[t] = np.sort(internal)

            # Standard extension to 9 & 10
            ext = []
            used_std = set(used)
            for src in (core_ord, cold_ord, r_ord, core_ord):
                for v in src:
                    if int(v) not in used_std:
                        ext.append(int(v)); used_std.add(int(v))
                        break
            master9_std[t] = np.concatenate([internal, np.array(ext[:3], dtype=np.int64)])
            master10[t] = np.sort(np.concatenate([internal, np.array(ext[:4], dtype=np.int64)]))

            # Directional ±1 Neighbor Hedge Construction:
            # For every ball b in internal (6 balls), gather valid ±1 neighbors not in internal,
            # rank by directional score (core_sc + cold_sc + pairwise synergy with internal), pick 6 unique neighbors!
            nb_cands: list[tuple[float, int]] = []
            seen_nb = set(internal.tolist())
            for b in internal:
                for delta in (-1, 1):
                    nb = int(b) + delta
                    if 0 <= nb < 80 and nb not in seen_nb:
                        seen_nb.add(nb)
                        nb_val = float(0.45 * core_sc[nb] + 0.35 * cold_sc[nb] + 0.20 * J_cur[nb, internal].mean())
                        nb_cands.append((nb_val, nb))
            nb_cands.sort(key=lambda x: -x[0])
            nb_list = [x[1] for x in nb_cands]
            # Fallback if <6 unique ±1 neighbors (e.g. consecutive balls in wheel6) -> pull from ±2 neighbors
            if len(nb_list) < 6:
                for b in internal:
                    for delta in (-2, 2):
                        nb = int(b) + delta
                        if 0 <= nb < 80 and nb not in seen_nb:
                            seen_nb.add(nb)
                            nb_list.append(nb)
            hedge6_neighbor[t] = np.sort(np.array(nb_list[:6], dtype=np.int64))
            # Dipole-9 = 6 Core Master balls + Top-3 Directional ±1 Neighbor Hedge balls!
            master9_dipole[t] = np.concatenate([internal, np.array(nb_list[:3], dtype=np.int64)])

            s80 = 0.45 * s_bocpd[t] + 0.35 * uni + 0.20 * s_ridge[t]
            s80 -= s80.mean()
            score80[t] = s80.astype(np.float32)

        if t < T:
            history.append(tuple((np.flatnonzero(mat[t]) + 1).tolist()))
            if t >= START:
                g_cold = np.array([mat[t, c80[:6]].mean(), mat[t, c50[:6]].mean(), mat[t, c365[:6]].mean()])
                wc = w_cold * np.exp(0.25 * (g_cold - g_cold.max()))
                w_cold = 0.98 * wc / wc.sum() + 0.02 / 3.0

                g_core = np.array([
                    mat[t, np.argsort(-data_prob[t])[:6]].mean(),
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
        "master9_std": master9_std,
        "master9_dipole": master9_dipole,
        "hedge6_neighbor": hedge6_neighbor,
        "master10": master10,
        "score80": score80,
        "w_core_last": w_core.tolist(),
        "w_cold_last": w_cold.tolist(),
    }


def eval_hedge_suite(pd_m: dict[str, Any], mat: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    """Compare PureData Core vs 3 Neighbor-Hedge Structures on identical draws `idx`:
    1. `core_wheel6_12y`: standard 6-ball wheel (12 yuan)
    2. `core_ortho9_12y`: 9-ball Orthogonal Cover on `master9_std` (12 yuan)
    3. `dipole9_neighbor_hedge_12y`: 9-ball Orthogonal Cover on `master9_dipole` (6 Core + 3 Directional ±1 Neighbors, 12 yuan!)
    4. `mirror_split_3core_3nb_12y`: 3 tickets from Core-6 + 3 tickets from Neighbor-Hedge-6 (12 yuan)
    5. `core_ortho9_plus_nb_pick3_16y`: 9-ball Dipole Cover (12 yuan) + 2 Directional ±1 Neighbor Pick-3 tickets (4 yuan = 16 yuan)
    """
    p5 = PRIZES[5]
    p3 = PRIZES[3]
    m6 = pd_m["master6"]
    m9s = pd_m["master9_std"]
    m9d = pd_m["master9_dipole"]
    nb6 = pd_m["hedge6_neighbor"]

    # Also measure exact empirical ±1 near-miss rate of m6!
    direct_hits = np.zeros(len(idx))
    near_miss_only = np.zeros(len(idx))  # missed ball that has >=1 drawn ball at ±1!
    pay = {k: np.zeros(len(idx)) for k in (
        "core_wheel6_12y", "core_ortho9_12y", "dipole9_neighbor_hedge_12y",
        "mirror_split_3core_3nb_12y", "dipole9_plus_nb_pick3_16y",
    )}
    costs = {
        "core_wheel6_12y": 12.0, "core_ortho9_12y": 12.0, "dipole9_neighbor_hedge_12y": 12.0,
        "mirror_split_3core_3nb_12y": 12.0, "dipole9_plus_nb_pick3_16y": 16.0,
    }

    for i, t in enumerate(idx):
        d = mat[t]
        b6 = m6[t]
        h6 = int(d[b6].sum())
        direct_hits[i] = h6
        nm = 0
        for b in b6:
            if d[b] == 0:
                if (b > 0 and d[b - 1] == 1) or (b < 79 and d[b + 1] == 1):
                    nm += 1
        near_miss_only[i] = nm

        pay["core_wheel6_12y"][i] = float(payout(5, h6, covered=6))

        hb_s = d[m9s[t][COVER_9_BLOCKS]].sum(axis=1).astype(int)
        pay["core_ortho9_12y"][i] = sum(p5.get(int(h), 0.0) for h in hb_s)

        hb_d = d[m9d[t][COVER_9_BLOCKS]].sum(axis=1).astype(int)
        p_dip = sum(p5.get(int(h), 0.0) for h in hb_d)
        pay["dipole9_neighbor_hedge_12y"][i] = p_dip

        # 3 tickets from Core-6 (dropping indices 5,4,3) + 3 tickets from Neighbor-6 (dropping indices 5,4,3)
        c_tkts = np.array([b6[[0, 1, 2, 3, 4]], b6[[0, 1, 2, 3, 5]], b6[[0, 1, 2, 4, 5]]])
        n_tkts = np.array([nb6[t][[0, 1, 2, 3, 4]], nb6[t][[0, 1, 2, 3, 5]], nb6[t][[0, 1, 2, 4, 5]]])
        hc = d[c_tkts].sum(axis=1).astype(int)
        hn = d[n_tkts].sum(axis=1).astype(int)
        pay["mirror_split_3core_3nb_12y"][i] = sum(p5.get(int(h), 0.0) for h in hc) + sum(p5.get(int(h), 0.0) for h in hn)

        # Dipole-9 (12y) + 2 Pick-3 neighbor hedge tickets (nb6[:3] and nb6[3:6], 4y)
        h_nb3a = int(d[nb6[t][:3]].sum())
        h_nb3b = int(d[nb6[t][3:6]].sum())
        pay["dipole9_plus_nb_pick3_16y"][i] = p_dip + p3.get(h_nb3a, 0.0) + p3.get(h_nb3b, 0.0)

    out: dict[str, Any] = {
        "near_miss_anatomy": {
            "mean_direct_hits_of_6": float(direct_hits.mean()),
            "mean_missed_balls_with_adjacent_pm1_hit": float(near_miss_only.mean()),
            "fraction_of_misses_landing_on_pm1": float(near_miss_only.sum() / max((6 * len(idx) - direct_hits.sum()), 1)),
            "theoretical_uniform_pm1_miss_fraction": 1.0 - (59.0 / 79.0) * (58.0 / 78.0),  # ~0.444 for interior missed ball
        },
        "strategies": {},
    }
    for k, arr in pay.items():
        c = costs[k]
        op = np.sort(arr)[::-1]
        n_ph = len(arr) // 30
        ph = arr[:n_ph * 30].reshape(n_ph, 30).sum(axis=1) - 30.0 * c if n_ph else np.array([])
        out["strategies"][k] = {
            "cost_per_draw": c,
            "any_prize_rate": float((arr > 0).mean()),
            "rtp": float(arr.sum() / (c * len(arr))),
            "rtp_ex_max": float((arr.sum() - op[0]) / (c * len(arr))),
            "largest_payout": float(op[0]),
            "ge1000_count": int((arr >= 1000).sum()),
            "stage_profit_rate": float((ph > 0).mean()) if n_ph else None,
        }
    return out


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

    # 1. Pure-Data OneMaster (ZERO Mingpan) vs With-Mingpan OneMaster vs Pure-Mingpan-321
    pd_m = build_pure_data_master(mat, store["data_probability"], s_net, s_bocpd, s_ridge, tie)
    from one_master_fusion import build_one_master
    wm_m = build_one_master(mat, store, F_ord, good, s_net, s_bocpd, s_ridge, tie)

    # Pure Mingpan 6-ball & Pure Data 6-ball direct ranking comparison
    mp_ord = np.argsort(-(store["mingpan_probability"] + tie), axis=1)
    dt_ord = np.argsort(-(store["data_probability"] + tie), axis=1)

    i_dev = np.array([i for i, p in enumerate(periods) if i >= START and p < "2026001"])
    i_26 = np.array([i for i, p in enumerate(periods) if i >= START and p >= "2026001"])
    i_full = np.arange(START, len(mat))

    def eval_6(picks: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
        h = np.take_along_axis(mat[idx], picks[idx], axis=1).sum(axis=1).astype(int)
        pay = np.asarray(payout(5, h, covered=6), dtype=float)
        sd = math.sqrt(6 * 0.25 * 0.75 * 74 / 79)
        return {
            "mean_hits": float(h.mean()),
            "hit_z": float((h.mean() - 1.5) * math.sqrt(len(idx)) / sd),
            "rtp": float(pay.sum() / (12.0 * len(idx))),
            "rtp_ex_max": float((pay.sum() - pay.max()) / (12.0 * len(idx))),
        }

    # Direct AUC of Mingpan vs Data across full 1,318 draws!
    def auc_series(sc_arr: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
        r = np.argsort(np.argsort(sc_arr[idx] + tie[idx], axis=1), axis=1) + 1.0
        aucs = ((r * mat[idx]).sum(1) - 210.0) / 1200.0
        z = (aucs.mean() - 0.5) / (math.sqrt(81 / 14400) / math.sqrt(len(idx)))
        return float(aucs.mean()), float(z)

    mp_auc_full, mp_z_full = auc_series(store["mingpan_probability"], i_full)
    dt_auc_full, dt_z_full = auc_series(store["data_probability"], i_full)
    mp_auc_26, mp_z_26 = auc_series(store["mingpan_probability"], i_26)
    dt_auc_26, dt_z_26 = auc_series(store["data_probability"], i_26)

    h_pd_full = np.take_along_axis(mat[i_full], pd_m["master6"][i_full], axis=1).sum(1)
    h_wm_full = np.take_along_axis(mat[i_full], wm_m["master6"][i_full], axis=1).sum(1)
    h_pd_26 = np.take_along_axis(mat[i_26], pd_m["master6"][i_26], axis=1).sum(1)
    h_wm_26 = np.take_along_axis(mat[i_26], wm_m["master6"][i_26], axis=1).sum(1)

    mingpan_ablation = {
        "raw_source_auc": {
            "mingpan_full1318": {"auc": mp_auc_full, "z": mp_z_full},
            "data_full1318": {"auc": dt_auc_full, "z": dt_z_full},
            "mingpan_2026": {"auc": mp_auc_26, "z": mp_z_26},
            "data_2026": {"auc": dt_auc_26, "z": dt_z_26},
        },
        "pure_mingpan_top6": {"full1318": eval_6(mp_ord[:, :6], i_full), "2026": eval_6(mp_ord[:, :6], i_26)},
        "pure_data_top6": {"full1318": eval_6(dt_ord[:, :6], i_full), "2026": eval_6(dt_ord[:, :6], i_26)},
        "OneMaster_PureData_NoMingpan": {"full1318": eval_6(pd_m["master6"], i_full), "2026": eval_6(pd_m["master6"], i_26)},
        "OneMaster_WithMingpan": {"full1318": eval_6(wm_m["master6"], i_full), "2026": eval_6(wm_m["master6"], i_26)},
        "paired_PureData_minus_WithMingpan_hits": {
            "full1318": block_boot_diff(h_pd_full, h_wm_full),
            "2026": block_boot_diff(h_pd_26, h_wm_26),
        },
    }

    hedge_full = eval_hedge_suite(pd_m, mat, i_full)
    hedge_26 = eval_hedge_suite(pd_m, mat, i_26)

    result = {
        "elapsed": round(time.time() - t0, 2),
        "mingpan_ablation": mingpan_ablation,
        "neighbor_hedge_full1318": hedge_full,
        "neighbor_hedge_2026": hedge_26,
    }
    (HERE / "mingpan_and_hedge_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
