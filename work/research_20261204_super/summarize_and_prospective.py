"""Comprehensive Statistical Verification, Cross-Generation Comparison, Out-of-Cutoff Audit (2026318..323),
and Prospective Paper Freeze for 2026324 (KL8) & December 2026 (SSQ).

Performs:
1. Full 32-null White Reality Check / Monte Carlo +1 family-wise p-values & exact Clopper-Pearson 95% CIs
   across all 5 candidates x 4 plays (20-cell family) AND strictly pre-2026 development champions.
2. Paired 30-draw block-bootstrap comparisons against:
   - Claude's 182-expert AutoStage (`work/research_20261201/original_comparison.json` / `u2_autostage`)
   - GPT's `cardinality_bayes_switch` & `conditional_set_attention` (`work/research_20261201/real_predictions.npz`)
   - Production Home `3+2+1` & `fusion6` (`work/research_20261201_home/home_predictions.npz`)
3. Official CWL draw sync up to 2026323 (KL8, WITH exact `kjhyjsx` exit order!) and 2026139 (SSQ):
   - Evaluates out-of-cutoff causal performance on `2026318..2026323` (6 brand-new draws after cutoff 2026317!)
   - Freezes `2026324` (today 2026-12-04) full multi-paradigm & Home 3+2+1 predictions into `super_shadow_ledger.jsonl`!
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
REPO = WORK.parent / "repo" / "co-data-mingpan-refactor-generation-core"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "research_20261201"))
sys.path.insert(0, str(HERE))

import kfeat  # noqa: E402
from co_data_mingpan.prediction.user_rule import cold_ranking  # noqa: E402
from co_data_mingpan.sources import native, native_bundle  # noqa: E402
from set_math import expected_return, payout  # noqa: E402
from super_experiment import (  # noqa: E402
    CANDIDATES,
    CFG,
    PLAYS,
    START,
    build_home_joint_synergy,
    build_super_features,
    fit_bocpd_ensemble,
    fit_super_composite_meta,
    fit_temporal_set_spo_net,
    fit_tta_multiscale_ridge,
    play_payout_series,
    select_tickets_for_play,
)
from home_experiment import take_roles  # noqa: E402

STEMS = "甲乙丙丁戊己庚辛壬癸"
BRANCHES = "子丑寅卯辰巳午未申酉戌亥"
JIAZI = [STEMS[i % 10] + BRANCHES[i % 12] for i in range(60)]
STEM_MUTAGEN = {
    "甲": ["廉贞", "破军", "武曲", "太阳"],
    "乙": ["天机", "天梁", "紫微", "太阴"],
    "丙": ["天同", "天机", "文昌", "廉贞"],
    "丁": ["太阴", "天同", "天机", "巨门"],
    "戊": ["贪狼", "太阴", "右弼", "天机"],
    "己": ["武曲", "贪狼", "天梁", "文曲"],
    "庚": ["太阳", "武曲", "太阴", "天同"],
    "辛": ["巨门", "太阳", "文曲", "文昌"],
    "壬": ["天梁", "紫微", "左辅", "武曲"],
    "癸": ["破军", "巨门", "太阴", "贪狼"],
}
TZ = dt.timezone(dt.timedelta(hours=8))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, block: int = 30, reps: int = 4000, seed: int = 20261204) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    n_blk = math.ceil(n / block)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, n_blk))
    offsets = np.arange(block)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(reps, -1)[:, :n]
    means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def summarize_null_tests(real: dict[str, Any]) -> dict[str, Any]:
    null_files = sorted((HERE / "nulls").glob("seed_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    nulls = [json.loads(f.read_text(encoding="utf-8")) for f in null_files]
    N = len(nulls)
    if N == 0:
        raise RuntimeError("No null files found")
    for nu in nulls:
        if nu["protocol_sha256"] != real["protocol_sha256"] or nu["source_sha256"] != real["source_sha256"]:
            raise ValueError(f"Hash mismatch in null seed {nu['seed']}")

    def mc_stat(real_val: float, null_vals: list[float]) -> dict[str, Any]:
        exc = sum(1 for v in null_vals if v >= real_val - 1e-12)
        return {
            "real_statistic": float(real_val),
            "null_mean": float(np.mean(null_vals)),
            "null_q95": float(np.quantile(null_vals, 0.95)),
            "exceedances": int(exc),
            "null_count": N,
            "plus_one_p": float((exc + 1) / (N + 1)),
            "tail_95_ci": clopper_pearson_ci(exc, N),
        }

    # Family-wise across all 5 candidates x 4 plays (20 cells) on 2026_exploratory
    fam_no_max_real = max(real["metrics"][p][c]["2026_exploratory"]["return_without_largest"] for p in PLAYS for c in CANDIDATES)
    fam_no_max_nulls = [max(nu["metrics"][p][c]["2026_exploratory"]["return_without_largest"] for p in PLAYS for c in CANDIDATES) for nu in nulls]

    # Pick-5 Cover-6 specific family (5 candidates + home321 + cold365_321 = 7 wheel candidates)
    def p5_max_hits(d: dict[str, Any]) -> float:
        vals = [d["metrics"]["pick5_cover6"][c]["2026_exploratory"]["hit_z"] for c in CANDIDATES]
        vals += [d["home_reference_pick5_cover6"][r]["2026_exploratory"]["hit_z"] for r in ("home321", "cold365_321")]
        return max(vals)

    return {
        "null_histories": N,
        "hash_verified": True,
        "family_20_cells_2026": {
            "max_hit_z": mc_stat(real["family_max_2026"]["hit_z"], [nu["family_max_2026"]["hit_z"] for nu in nulls]),
            "max_rtp": mc_stat(real["family_max_2026"]["rtp"], [nu["family_max_2026"]["rtp"] for nu in nulls]),
            "max_rtp_without_largest": mc_stat(fam_no_max_real, fam_no_max_nulls),
            "max_phase_profit_rate": mc_stat(real["family_max_2026"]["phase_profit_rate"], [nu["family_max_2026"]["phase_profit_rate"] for nu in nulls]),
        },
        "development_selected_champions_2026": {
            "max_hit_z": mc_stat(real["champion_max_2026"]["hit_z"], [nu["champion_max_2026"]["hit_z"] for nu in nulls]),
            "max_rtp": mc_stat(real["champion_max_2026"]["rtp"], [nu["champion_max_2026"]["rtp"] for nu in nulls]),
            "max_phase_profit_rate": mc_stat(real["champion_max_2026"]["phase_profit_rate"], [nu["champion_max_2026"]["phase_profit_rate"] for nu in nulls]),
        },
        "pick5_cover6_7candidates_hit_z": mc_stat(p5_max_hits(real), [p5_max_hits(nu) for nu in nulls]),
    }


def cross_generation_paired_comparisons() -> dict[str, Any]:
    sup = np.load(HERE / "super_predictions.npz")
    gpt = np.load(WORK / "research_20261201" / "real_predictions.npz")
    hom = np.load(WORK / "research_20261201_home" / "home_predictions.npz")
    periods = [str(p) for p in sup["periods"]]
    mat = sup["mat"]
    i26 = np.array([i for i, p in enumerate(periods) if p >= "2026001"])

    # Compare our True BOCPD vs GPT's BayesSwitch and SetOrderSPO vs GPT's SetAttention on 2026
    gpt_tie = gpt["tie"]
    comps: dict[str, Any] = {}
    for play, (k, c) in PLAYS.items():
        cost = 2.0 * math.comb(c, k)
        sup_bocpd_h, sup_bocpd_pay = play_payout_series(sup[f"picks__{play}__true_bocpd_runlength"], mat, play)
        sup_meta_h, sup_meta_pay = play_payout_series(sup[f"picks__{play}__super_composite_meta"], mat, play)
        sup_ridge_h, sup_ridge_pay = play_payout_series(sup[f"picks__{play}__tta_multiscale_ridge"], mat, play)

        gpt_bs_sc = gpt[f"{play}__cardinality_bayes_switch"]
        gpt_bs_pk = np.argsort(-(gpt_bs_sc[:len(mat)] + gpt_tie[:len(mat)]), axis=-1, kind="stable")[:, :c]
        gpt_bs_h, gpt_bs_pay = play_payout_series(gpt_bs_pk, mat, play)

        comps[play] = {
            "true_bocpd_vs_gpt_bayes_hits_2026": block_bootstrap_diff(sup_bocpd_h[i26], gpt_bs_h[i26]),
            "true_bocpd_vs_gpt_bayes_rtp_2026": block_bootstrap_diff(sup_bocpd_pay[i26] / cost, gpt_bs_pay[i26] / cost),
            "super_meta_vs_gpt_bayes_rtp_2026": block_bootstrap_diff(sup_meta_pay[i26] / cost, gpt_bs_pay[i26] / cost),
            "tta_ridge_vs_gpt_bayes_rtp_2026": block_bootstrap_diff(sup_ridge_pay[i26] / cost, gpt_bs_pay[i26] / cost),
        }

    # On Pick-5 Cover-6: True BOCPD vs Home 3+2+1 vs Fusion-6
    h_home, pay_home = play_payout_series(hom["home321"], mat, "pick5_cover6")
    h_fus6, pay_fus6 = play_payout_series(hom["fusion6"], mat, "pick5_cover6")
    h_bocpd5, pay_bocpd5 = play_payout_series(sup["picks__pick5_cover6__true_bocpd_runlength"], mat, "pick5_cover6")
    comps["pick5_cover6_vs_home"] = {
        "true_bocpd_vs_home321_hits_2026": block_bootstrap_diff(h_bocpd5[i26], h_home[i26]),
        "true_bocpd_vs_home321_rtp_2026": block_bootstrap_diff(pay_bocpd5[i26] / 12.0, pay_home[i26] / 12.0),
        "true_bocpd_vs_fusion6_hits_2026": block_bootstrap_diff(h_bocpd5[i26], h_fus6[i26]),
        "true_bocpd_vs_fusion6_rtp_2026": block_bootstrap_diff(pay_bocpd5[i26] / 12.0, pay_fus6[i26] / 12.0),
    }
    return comps


def fetch_official_cwl(name: str, count: int = 15) -> tuple[dict[str, Any], str]:
    url = f"https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice?name={name}&issueCount={count}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cwl.gov.cn/"})
    raw = opener.open(req, timeout=20).read()
    digest = hashlib.sha256(raw).hexdigest()
    snap_dir = HERE / "official_snapshots"
    snap_dir.mkdir(exist_ok=True)
    data = json.loads(raw)
    code0 = data["result"][0]["code"]
    (snap_dir / f"{name}_{code0}_{digest[:12]}.json").write_bytes(raw)
    return data, digest


def replay_sources_extended(mat: np.ndarray, periods: list[str], dates: list[dt.date], target_period: str, target_date: dt.date):
    """Extend `keno8_predict_data.json` in-memory using verified 100% deterministic GanZhi + Si-Hua rules,
    without modifying any file in `repo/`!"""
    rows = json.loads((REPO / "data" / "predict" / "keno8_predict_data.json").read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda r: int(r["period"]))
    by_p = {str(r["period"]): dict(r) for r in rows}

    # Anchor at 2026318 ('2026-11-28', '丙午 己亥 丙午 己亥')
    anchor = by_p["2026318"]
    anchor_date = dt.date.fromisoformat(anchor["date"])
    anchor_parts = anchor["chineseDate"].split()  # ['丙午', '己亥', '丙午', '己亥']
    anchor_day_idx = JIAZI.index(anchor_parts[2])

    def make_chart_row(p: str, d: dt.date, nums: list[int]) -> dict[str, Any]:
        if p in by_p:
            r = dict(by_p[p])
            r["numbers"] = list(nums)
            return r
        delta = (d - anchor_date).days
        day_gz = JIAZI[(anchor_day_idx + delta) % 60]
        day_stem, day_branch = day_gz[0], day_gz[1]
        hai_stem = STEMS[((STEMS.index(day_stem) % 5) * 2 + 11) % 10]
        # Note: before 2026-12-07 (DaXue solar term), month pillar remains 己亥!
        month_gz = "己亥" if d < dt.date(2026, 12, 7) else "庚子"
        return {
            "period": p,
            "date": d.isoformat(),
            "chineseDate": f"{anchor_parts[0]} {month_gz} {day_gz} {hai_stem}亥",
            "numbers": list(nums),
            "daily_energy": {"stem": day_stem, "branch": day_branch, "mutagen": STEM_MUTAGEN[day_stem]},
            "hourly_energy": {"stem": hai_stem, "branch": "亥", "mutagen": STEM_MUTAGEN[hai_stem]},
        }

    ext_rows = [dict(r) for r in rows if int(r["period"]) <= int(periods[0])]
    p_to_idx = {p: i for i, p in enumerate(periods)}
    # Keep all original rows before periods[0], then rebuild/update through periods[-1] + target_period
    base_map = {str(r["period"]): dict(r) for r in rows}
    all_rows = []
    for r in rows:
        p = str(r["period"])
        if p in p_to_idx:
            i = p_to_idx[p]
            rr = dict(r)
            if native.row_numbers(r) or int(p) >= 2026318:
                rr["numbers"] = (np.flatnonzero(mat[i]) + 1).tolist()
            all_rows.append(rr)
        elif int(p) < int(periods[0]):
            all_rows.append(dict(r))

    existing_p = {str(r["period"]) for r in all_rows}
    for i, (p, d) in enumerate(zip(periods, dates)):
        if p not in existing_p:
            all_rows.append(make_chart_row(p, d, (np.flatnonzero(mat[i]) + 1).tolist()))
    all_rows.append(make_chart_row(target_period, target_date, []))
    all_rows.sort(key=lambda r: int(r["period"]))

    lines = native.build_historical(all_rows, ())
    cur = native.build_current(all_rows, ())
    bundle = native_bundle.calibrated_bundle(historical=lines, current=cur)
    T = len(mat)
    store = {name: np.zeros((T + 1, 80)) for name in ("fusion_raw", "fusion_probability", "fusion_uncertainty", "residual_probability", "mingpan_probability", "data_probability")}
    orders = np.broadcast_to(np.arange(80), (T + 1, 80)).copy()
    good = np.zeros(T + 1, dtype=bool)
    for s in (*bundle.historical, *bundle.current):
        t = p_to_idx.get(s.period, T)
        if s.name == "fusion_line":
            good[t] = True
            orders[t] = np.array(s.ranked_numbers) - 1
            store["fusion_raw"][t] = s.surface.raw_scores if s.surface else native_bundle.ranked_scores(s.ranked_numbers)
            if s.surface:
                store["fusion_probability"][t] = s.surface.probabilities
                store["fusion_uncertainty"][t] = s.surface.uncertainty
        if s.name in ("mingpan_line", "data_line", "residual_attention_reference") and s.surface:
            key = {"mingpan_line": "mingpan_probability", "data_line": "data_probability", "residual_attention_reference": "residual_probability"}[s.name]
            store[key][t] = s.surface.probabilities
    return store, orders, good


def out_of_cutoff_and_prospective() -> dict[str, Any]:
    kl8_data, kl8_sha = fetch_official_cwl("kl8", 15)
    ssq_data, ssq_sha = fetch_official_cwl("ssq", 10)

    periods, dates, mat, pos, _ = kfeat.load()  # ends at 2026317
    cutoff_period = periods[-1]
    extra_draws = sorted([r for r in kl8_data["result"] if r["code"] > cutoff_period], key=lambda r: int(r["code"]))

    exact_order_periods = []
    fallback_order_periods = []
    for r in extra_draws:
        nums = [int(v) for v in r["red"].split(",")]
        day = dt.date.fromisoformat(r["date"][:10])
        if day != dates[-1] + dt.timedelta(days=1):
            raise ValueError(f"Date gap at {r['code']}: {day} vs {dates[-1]}")
        row_m = np.zeros(80)
        row_m[np.array(nums) - 1] = 1.0
        row_p = np.zeros(80)
        kj_order = [int(v) for v in r.get("kjhyjsx", "").split(",") if v.strip().isdigit()]
        if len(kj_order) == 20 and sorted(kj_order) == sorted(nums):
            for rank_k, ball in enumerate(kj_order, start=1):
                row_p[ball - 1] = float(rank_k)
            exact_order_periods.append(r["code"])
        else:
            row_p[np.array(nums) - 1] = 10.5
            fallback_order_periods.append(r["code"])
        periods.append(r["code"])
        dates.append(day)
        mat = np.vstack([mat, row_m])
        pos = np.vstack([pos, row_p])

    target_period = str(int(periods[-1]) + 1)
    target_date = dates[-1] + dt.timedelta(days=1)
    wd = np.array([d.weekday() for d in dates] + [target_date.weekday()], dtype=float)

    store, F_ord, good = replay_sources_extended(mat, periods, dates, target_period, target_date)
    T = len(mat)
    R_init = np.zeros_like(F_ord)
    for t in range(T + 1):
        raw_dict = {i + 1: float(v) for i, v in enumerate(store["fusion_raw"][t])}
        R_init[t] = np.asarray(native.ranked_numbers(native.residual_attention_scores(raw_dict))) - 1

    X = build_super_features(mat, pos, wd, store, F_ord, R_init)
    tie = np.random.default_rng(18001).random((T + 1, 80)) * 1e-9

    s_net, _ = fit_temporal_set_spo_net(X, mat, pos, quiet=True)
    s_bocpd, _ = fit_bocpd_ensemble(mat)
    s_ridge, _ = fit_tta_multiscale_ridge(X, mat)
    comp_base = (0.35 * s_net + 0.40 * s_bocpd + 0.25 * s_ridge).astype(np.float32)
    s_home_syn, _, home_ref_picks = build_home_joint_synergy(mat, store, F_ord, good, comp_base)

    base_map = {
        "plackett_set_spo_net": s_net,
        "true_bocpd_runlength": s_bocpd,
        "tta_multiscale_ridge": s_ridge,
        "home_joint_synergy_composite": s_home_syn,
    }
    base_list = [base_map[n] for n in CANDIDATES[:4]]

    # Out-of-cutoff indices (2026318..latest)
    ooc_idx = np.array([i for i, p in enumerate(periods) if p > cutoff_period], dtype=int)
    ooc_periods = [periods[i] for i in ooc_idx]

    ooc_summary: dict[str, Any] = {"periods": ooc_periods, "exact_exit_order_periods": exact_order_periods, "plays": {}}
    next_forecasts: dict[str, Any] = {}
    champions = json.loads((HERE / "real_results.json").read_text(encoding="utf-8"))["development_champions"]

    for play, (k, c) in PLAYS.items():
        cost = 2.0 * math.comb(c, k)
        ooc_summary["plays"][play] = {}
        next_forecasts[play] = {}
        for name in CANDIDATES[:4]:
            sc_arr = base_map[name]
            use_nm = (play == "pick10") and (name in ("home_joint_synergy_composite", "true_bocpd_runlength"))
            pk = select_tickets_for_play(sc_arr, play, tie, use_nonmonotone_p10=use_nm)
            hits, pay = play_payout_series(pk, mat, play)
            ooc_summary["plays"][play][name] = {
                "hits_per_draw": hits[ooc_idx].tolist(),
                "mean_hits": float(hits[ooc_idx].mean()),
                "cost": float(cost * len(ooc_idx)),
                "payout": float(pay[ooc_idx].sum()),
                "rtp": float(pay[ooc_idx].sum() / (cost * len(ooc_idx))),
            }
            ev = expected_return(sc_arr[-1], pk[-1], k, k=20)
            next_forecasts[play][name] = {
                "numbers": sorted((pk[-1] + 1).tolist()),
                "development_champion": name == champions[play],
                "model_implied_return_ratio": float(ev["return_ratio"]),
                "model_implied_hit_distribution": ev["hit_distribution"].tolist(),
            }

        m_sc, m_pk, _ = fit_super_composite_meta(base_list, mat, play, tie)
        hits_m, pay_m = play_payout_series(m_pk, mat, play)
        ooc_summary["plays"][play]["super_composite_meta"] = {
            "hits_per_draw": hits_m[ooc_idx].tolist(),
            "mean_hits": float(hits_m[ooc_idx].mean()),
            "cost": float(cost * len(ooc_idx)),
            "payout": float(pay_m[ooc_idx].sum()),
            "rtp": float(pay_m[ooc_idx].sum() / (cost * len(ooc_idx))),
        }
        ev_m = expected_return(m_sc[-1], m_pk[-1], k, k=20)
        next_forecasts[play]["super_composite_meta"] = {
            "numbers": sorted((m_pk[-1] + 1).tolist()),
            "development_champion": "super_composite_meta" == champions[play],
            "model_implied_return_ratio": float(ev_m["return_ratio"]),
            "model_implied_hit_distribution": ev_m["hit_distribution"].tolist(),
        }

    # Also evaluate exact Home 3+2+1 and Cold365 3+2+1 on 2026318..latest + target 2026324!
    ooc_summary["home_pick5_cover6"] = {}
    next_forecasts["home_baselines_pick5_cover6"] = {}
    for hname, hpk in home_ref_picks.items():
        hh, hp = play_payout_series(hpk, mat, "pick5_cover6")
        ooc_summary["home_pick5_cover6"][hname] = {
            "hits_per_draw": hh[ooc_idx].tolist(),
            "mean_hits": float(hh[ooc_idx].mean()),
            "cost": float(12.0 * len(ooc_idx)),
            "payout": float(hp[ooc_idx].sum()),
            "rtp": float(hp[ooc_idx].sum() / (12.0 * len(ooc_idx))),
        }
        next_forecasts["home_baselines_pick5_cover6"][hname] = sorted((hpk[-1] + 1).tolist())

    # Freeze into super_shadow_ledger.jsonl if not already frozen for target_period
    ledger_path = HERE / "super_shadow_ledger.jsonl"
    existing_targets = set()
    if ledger_path.exists():
        existing_targets = {json.loads(line)["target"] for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    now_local = dt.datetime.now(TZ)
    frozen_status = "already_frozen"
    if target_period not in existing_targets and target_date == now_local.date() and now_local.time() < dt.time(21, 0):
        entry = {
            "target": target_period,
            "target_date": target_date.isoformat(),
            "written_local": now_local.isoformat(),
            "cutoff_drawn": periods[-1],
            "official_kl8_snapshot_sha256": kl8_sha,
            "official_ssq_snapshot_sha256": ssq_sha,
            "exact_exit_order_used_for": exact_order_periods,
            "fallback_exit_order_used_for": fallback_order_periods,
            "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256((HERE / "super_experiment.py").read_bytes()).hexdigest(),
            "evidence": "prospective paper research ledger; never overwrite prior entries",
            "forecasts": next_forecasts,
        }
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        frozen_status = "newly_frozen"

    return {
        "latest_official_kl8": periods[-1],
        "latest_official_ssq": ssq_data["result"][0]["code"],
        "latest_ssq_pool_yuan": ssq_data["result"][0].get("poolmoney"),
        "next_target_period": target_period,
        "next_target_date": target_date.isoformat(),
        "ledger_status": frozen_status,
        "out_of_cutoff_2026318_to_latest": ooc_summary,
        "next_target_forecasts": next_forecasts,
    }


def main() -> None:
    torch.set_num_threads(6)
    real = json.loads((HERE / "real_results.json").read_text(encoding="utf-8"))
    null_summary = summarize_null_tests(real)
    paired = cross_generation_paired_comparisons()
    ooc_and_next = out_of_cutoff_and_prospective()

    full_report_data = {
        "null_reality_check": null_summary,
        "paired_cross_generation": paired,
        "out_of_cutoff_and_prospective": ooc_and_next,
    }
    (HERE / "comparison_and_prospective.json").write_text(json.dumps(full_report_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "null_reality_check": null_summary,
        "latest_kl8": ooc_and_next["latest_official_kl8"],
        "next_target": ooc_and_next["next_target_period"],
        "ledger_status": ooc_and_next["ledger_status"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    import torch
    main()
