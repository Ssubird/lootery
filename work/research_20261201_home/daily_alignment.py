"""22-point historical block calibration vs daily all-prior calibration audit.

No production files or frozen experiment outputs are modified. Reconstruction is
retrospective: it verifies what the current daily algorithm would produce from
prior data, not what was actually timestamped/purchased on those historical dates.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent / "repo" / "co-data-mingpan-refactor-generation-core"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
import home_experiment as he
from co_data_mingpan.sources import native, native_bundle as nb
from co_data_mingpan.prediction.user_rule import cold_ranking, select_user_rule


def reconstruct_daily_target(rows, history_by_source, period):
    """Reconstruct today's native current path at a past target from prior rows.

    rows must be sorted and may include later rows. historical raw scores may be
    precomputed once; every calibrator uses only periods strictly before target.
    Returns the current fusion NumberSource, source RawLines and base surfaces.
    """
    cut = next(i for i, r in enumerate(rows) if str(r["period"]) == period)
    target_raw = native.build_current(rows[:cut + 1], ())
    prior = {name: tuple(r for r in group if int(r.period) < int(period))
             for name, group in history_by_source.items()}
    base = nb.current_sources(prior, target_raw)
    fusion = next(s for s in nb.assemble_period_sources(base) if s.name == "fusion_line")
    return fusion, target_raw, base


def home_ticket(fusion, draws):
    raw = fusion.surface.raw_scores if fusion.surface is not None else nb.ranked_scores(fusion.ranked_numbers)
    residual = native.ranked_numbers(native.residual_attention_scores({i + 1: float(v) for i, v in enumerate(raw)}))
    return select_user_rule(fusion_ranking=tuple(fusion.ranked_numbers),
                            residual_ranking=residual, history=draws), residual


def structural_checks():
    rng = np.random.default_rng(81222)
    cases = []
    for case in range(12):
        F = rng.permutation(80)
        R = rng.permutation(80)
        draws = [tuple((rng.choice(80, 20, replace=False) + 1).tolist()) for _ in range(90)]
        C = np.asarray(cold_ranking(draws)) - 1
        picks, roles = he.take_roles(F, C, R)
        exact = select_user_rule(fusion_ranking=tuple(F + 1), residual_ranking=tuple(R + 1), history=draws)
        assert len(set(picks)) == 6 and [len(role) for role in roles] == [3, 2, 1]
        assert tuple(sorted(picks + 1)) == exact
        pool, fallback = he.pool_pick(F, C, R, rng.normal(size=80))
        assert len(set(pool)) == 6
        assert set(pool[:3]) <= set(F[:6]) and set(pool[3:5]) <= set(C[:8]) and pool[5] in R[:6]
        cases.append({"case": case, "exact_user_rule_match": True, "pool_unique": True,
                      "pool_role_sizes": [3, 2, 1], "fallback": bool(fallback)})
    # Deliberately identical source ranks still need three disjoint assignments.
    F = C = R = np.arange(80)
    picks, roles = he.take_roles(F, C, R)
    assert picks.tolist() == [0, 1, 2, 3, 4, 5]
    assert [len(role) for role in roles] == [3, 2, 1]
    for quota in ((5, 0, 1), (4, 2, 0)):
        picks, roles = he.take_roles(F, C, R, quota)
        assert len(set(picks)) == 6 and tuple(map(len, roles)) == quota
    return {"random_cases": cases, "identical_rankings_and_zero_quota": "passed"}


if __name__ == "__main__":
    started = time.perf_counter()
    z = np.load(HERE / "home_predictions.npz")
    periods = [str(p) for p in z["periods"]]
    mat = z["mat"]
    period_index = {p: i for i, p in enumerate(periods)}
    requested = list(dict.fromkeys(periods[-20:] + ["2023101", "2025041"]))
    rows = json.loads((REPO / "data" / "predict" / "keno8_predict_data.json").read_text(encoding="utf-8-sig"))
    rows.sort(key=lambda r: int(r["period"]))
    raw_lines = native.build_historical(rows, ())
    grouped = nb.group_by_source(raw_lines)
    base_historical = nb.historical_sources(grouped, raw_lines)
    fused = nb.assemble_historical_sources(base_historical)
    historical = {s.period: s for s in fused if s.name == "fusion_line"}
    raw_by_period = {}
    for r in raw_lines:
        raw_by_period.setdefault(r.period, {})[r.source] = r
    prepared = time.perf_counter() - started
    results = []
    for period in requested:
        tick = time.perf_counter()
        historical_source = historical[period]
        daily_source, daily_raw, daily_base = reconstruct_daily_target(rows, grouped, period)
        draws = [tuple(sorted(s.actual_numbers)) for p, s in historical.items() if int(p) < int(period)]
        historical_ticket, historical_residual = home_ticket(historical_source, draws)
        daily_ticket, daily_residual = home_ticket(daily_source, draws)
        t = period_index[period]
        original_ticket = tuple(sorted(int(v) + 1 for v in z["home321"][t]))
        actual = set(np.flatnonzero(mat[t]) + 1)
        old_base = {s.name: s for s in base_historical if s.period == period}
        raw_diff = {r.source: float(np.max(np.abs(np.asarray(r.scores) - raw_by_period[period][r.source].scores)))
                    for r in daily_raw}
        result = {"period": period, "date": next(r["date"] for r in rows if str(r["period"]) == period),
                  "historical_ticket": list(historical_ticket), "original_experiment_ticket": list(original_ticket),
                  "original_matches_rebuilt": original_ticket == historical_ticket,
                  "daily_refit_ticket": list(daily_ticket), "ticket_changed": historical_ticket != daily_ticket,
                  "historical_hits": len(set(historical_ticket) & actual), "daily_refit_hits": len(set(daily_ticket) & actual),
                  "historical_fusion_top3": list(historical_source.ranked_numbers[:3]),
                  "daily_fusion_top3": list(daily_source.ranked_numbers[:3]),
                  "fusion_top3_order_changed": historical_source.ranked_numbers[:3] != daily_source.ranked_numbers[:3],
                  "fusion_top3_set_changed": set(historical_source.ranked_numbers[:3]) != set(daily_source.ranked_numbers[:3]),
                  "historical_trained_through": {n: s.surface.trained_through for n, s in old_base.items() if s.surface},
                  "daily_trained_through": {s.name: s.surface.trained_through for s in daily_base if s.surface},
                  "current_vs_historical_raw_max_abs_diff": raw_diff,
                  "seconds": time.perf_counter() - tick}
        results.append(result)
        print(period, "hist", historical_ticket, "daily", daily_ticket,
              "hits", result["historical_hits"], result["daily_refit_hits"], flush=True)
    recent = [r for r in results if r["period"] in set(periods[-20:])]
    rare = [r for r in results if r["period"] in {"2023101", "2025041"}]
    output = {"label": "retrospective reconstruction of the CURRENT daily algorithm; not timestamped historical purchases",
              "n": len(results), "preparation_seconds": prepared, "seconds": time.perf_counter() - started,
              "recent20": {"n": len(recent), "ticket_changed_count": sum(r["ticket_changed"] for r in recent),
                           "ticket_changed_rate": sum(r["ticket_changed"] for r in recent) / len(recent),
                           "fusion_top3_set_changed_count": sum(r["fusion_top3_set_changed"] for r in recent),
                           "historical_mean_hits": float(np.mean([r["historical_hits"] for r in recent])),
                           "daily_refit_mean_hits": float(np.mean([r["daily_refit_hits"] for r in recent]))},
              "rare_six_hit_checks": rare, "rows": results, "structure_checks": structural_checks()}
    (HERE / "daily_alignment.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("n", "seconds", "recent20")}, ensure_ascii=False), flush=True)
