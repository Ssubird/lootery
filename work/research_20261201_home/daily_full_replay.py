"""All-prior daily current reconstruction, real history only; no new ML training.

Shares/labels are cached but each target fits exactly the same isotonic training
arrays as fit_calibrator. Current raw scoring is called on the actual prefix.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from daily_alignment import REPO, home_ticket, reconstruct_daily_target
from co_data_mingpan.sources import native, native_bundle as nb
from co_data_mingpan.sources.surface_calibration import IsotonicSurfaceCalibrator
from set_math import payout


def summarize(picks, mat, periods, dates, idx, historical):
    h = np.take_along_axis(mat[idx], picks[idx], axis=1).sum(axis=1).astype(int)
    pay = np.asarray(payout(5, h, covered=6))
    order = np.sort(pay)[::-1]
    cost = 12.0 * len(idx)
    six = [{"period": periods[t], "date": dates[t], "ticket": (picks[t] + 1).tolist()}
           for t, hits in zip(idx, h) if hits == 6]
    changed = [not np.array_equal(np.sort(picks[t]), np.sort(historical[t])) for t in idx]
    nphases = len(idx) // 30
    phase = pay[:30 * nphases].reshape(nphases, 30).sum(axis=1) - 360
    return {"n": len(idx), "first": periods[idx[0]], "last": periods[idx[-1]],
            "mean_hits": float(h.mean()), "rtp": float(pay.sum() / cost),
            "remove_largest_rtp": float((pay.sum() - order[0]) / cost),
            "remove_two_largest_rtp": float((pay.sum() - order[:2].sum()) / cost),
            "cost": cost, "payout": float(pay.sum()), "largest_payout": float(order[0]),
            "hit_histogram": np.bincount(h, minlength=7).tolist(),
            "six_hit_dates": six, "vs_historical_same_candidate_ticket_changed_count": sum(changed),
            "vs_historical_same_candidate_ticket_changed_rate": float(np.mean(changed)),
            "complete_phases": nphases, "phase_profit_rate": float((phase > 0).mean()) if nphases else None}


if __name__ == "__main__":
    begin = time.perf_counter()
    z = np.load(HERE / "home_predictions.npz")
    periods = [str(p) for p in z["periods"]]
    mat = z["mat"]
    T = len(mat)
    rows = json.loads((REPO / "data" / "predict" / "keno8_predict_data.json").read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda r: int(r["period"]))
    row_index = {str(r["period"]): i for i, r in enumerate(rows)}
    dates_by_period = {str(r["period"]): r["date"] for r in rows}
    dates = [dates_by_period[p] for p in periods]
    raw = native.build_historical(rows, ())
    grouped = nb.group_by_source(raw)
    # Cache precisely the arrays fit_calibrator constructs, not aggregated or
    # approximate isotonic data. Every target still invokes a fresh exact fit.
    cached = {name: {"periods": np.array([int(r.period) for r in group]),
                      "shares": np.array([r.shares() for r in group], dtype=np.float64),
                      "labels": np.array([r.labels() for r in group], dtype=np.float64)}
              for name, group in grouped.items()}
    fused = nb.assemble_historical_sources(nb.historical_sources(grouped, raw))
    historic_fusion = sorted((s for s in fused if s.name == "fusion_line"), key=lambda s: int(s.period))
    fused_periods = np.array([int(s.period) for s in historic_fusion])
    fused_draws = [tuple(sorted(s.actual_numbers)) for s in historic_fusion]
    current = {name: np.full((T, 6), -1, dtype=int) for name in ("home321", "fusion6", "cold365_321")}
    cs = np.vstack([np.zeros((1, 80)), np.cumsum(mat, axis=0)])
    check_periods = {"2023101", "2025041", periods[-1]}
    equivalence = []
    for t in range(820, T):
        period = periods[t]
        target_raw = native.build_current(rows[:row_index[period] + 1], ())
        base = []
        for target in target_raw:
            data = cached[target.source]
            n = int(np.searchsorted(data["periods"], int(period)))
            calibrator = IsotonicSurfaceCalibrator(
                target.source, grouped[target.source][n - 1].period, n,
                (data["shares"][:n].reshape(-1), data["labels"][:n].reshape(-1)),
            )
            surface = calibrator.transform(target, in_sample=False)
            base.append(nb.to_source(target, surface))
        fusion = next(s for s in nb.assemble_period_sources(base) if s.name == "fusion_line")
        nprior = int(np.searchsorted(fused_periods, int(period)))
        home, residual = home_ticket(fusion, fused_draws[:nprior])
        current["home321"][t] = np.asarray(home) - 1
        current["fusion6"][t] = np.asarray(fusion.ranked_numbers[:6]) - 1
        frequency = cs[t] - cs[max(0, t - 365)]
        cold365 = tuple((np.lexsort((np.arange(80), frequency)) + 1).tolist())
        used = set(fusion.ranked_numbers[:3])
        cc = []
        for v in cold365:
            if v not in used:
                cc.append(v); used.add(v)
            if len(cc) == 2:
                break
        rr = next(v for v in residual if v not in used)
        current["cold365_321"][t] = np.asarray(sorted((*fusion.ranked_numbers[:3], *cc, rr))) - 1
        if period in check_periods:
            reference, _, _ = reconstruct_daily_target(rows, grouped, period)
            reference_home, _ = home_ticket(reference, fused_draws[:nprior])
            delta = float(np.max(np.abs(np.asarray(reference.surface.probabilities) - fusion.surface.probabilities)))
            assert reference_home == home and delta <= 1e-12
            equivalence.append({"period": period, "cached_vs_reference_max_probability_delta": delta,
                                "identical_home_ticket": True})
        if (t - 819) % 100 == 0 or t == T - 1:
            print(f"daily current replay {t - 819}/{T - 820} through {period}, elapsed {time.perf_counter() - begin:.1f}s", flush=True)
    idx = np.arange(820, T)
    segments = {"all": idx, "2026_exploratory": np.array([t for t in idx if periods[t].startswith("2026")])}
    for year in ("2023", "2024", "2025", "2026"):
        segments[year] = np.array([t for t in idx if periods[t].startswith(year)])
    result = {"label": "retrospective exact CURRENT all-prior recalibration; not actually timestamped historical tickets",
              "prize_basis": "current select5 prize table normalized to every historical period, six-number wheel 12 yuan",
              "n": len(idx), "data_last": periods[-1], "seconds": time.perf_counter() - begin,
              "cached_calibration_equivalence_checks": equivalence, "metrics": {}}
    for name, picks in current.items():
        result["metrics"][name] = {seg: summarize(picks, mat, periods, dates, ii, z[name])
                                   for seg, ii in segments.items() if len(ii)}
    (HERE / "daily_full_replay.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(HERE / "daily_full_picks.npz", periods=np.array(periods), mat=mat, evaluated_indices=idx, **current)
    print(json.dumps({name: result["metrics"][name]["all"] for name in current}, ensure_ascii=False), flush=True)
