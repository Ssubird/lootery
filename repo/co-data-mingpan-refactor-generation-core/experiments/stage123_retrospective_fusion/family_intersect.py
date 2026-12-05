# -*- coding: utf-8 -*-
"""Stage123 family: pairwise / triple intersections of 5 sources.

Sources: s52=stage52_main_union, data=line_data_pool12, mp=line_mingpan_pool12,
         res=line_residual_pool12, s109=stage109_primary_union.
Configs: all C(5,2)=10 pairs + C(5,3)=10 triples = 20.
Protocol: hypergeometric iid null, 2000-round permutation test, seed=123.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import math
import random
from itertools import combinations

DATASET = "F:/桌面/彩票预测/co-llm/experiments/stage123_retrospective_fusion/dataset.json"
OUT = "F:/桌面/彩票预测/co-llm/experiments/stage123_retrospective_fusion/family_intersect_results.json"

N_BALLS = 80
N_DRAWN = 20
PERM_ROUNDS = 2000
SEED = 123

SOURCE_FIELDS = {
    "s52": "stage52_main_union",
    "data": "line_data_pool12",
    "mp": "line_mingpan_pool12",
    "res": "line_residual_pool12",
    "s109": "stage109_primary_union",
}


def load_periods():
    with open(DATASET, encoding="utf-8") as f:
        return json.load(f)["periods"]


def source_set(period, name):
    """Return set of numbers for a source, or None if missing this period."""
    vals = period.get(SOURCE_FIELDS[name])
    if not vals:
        return None
    return set(vals)


def per_period_moments(k):
    """Hypergeometric mean/variance of hits for a pick of size k."""
    p = N_DRAWN / N_BALLS
    mean = k * p
    var = k * p * (1 - p) * (N_BALLS - k) / (N_BALLS - 1)
    return mean, var


def evaluate_config(periods, sources):
    """Per-period intersection of given sources; skip missing-source or empty periods."""
    rows = []
    for p in periods:
        sets = [source_set(p, s) for s in sources]
        if any(s is None for s in sets):
            continue  # a referenced source is missing this period
        inter = set.intersection(*sets)
        if not inter:
            continue  # k_t = 0, skip but counted as skipped_empty
        hits = len(inter & set(p["actual"]))
        rows.append({"period": p["period"], "k": len(inter), "hits": hits})
    return rows


def permutation_p(rows, obs_total, rng):
    """P(perm_total >= obs_total) with +1 smoothing; per-period uniform draws of size k_t."""
    count = 0
    nums = list(range(1, N_BALLS + 1))
    for _ in range(PERM_ROUNDS):
        total = 0
        for r in rows:
            picked = rng.sample(nums, r["k"])
            # hits against a fixed 20-number draw are exchangeable; draw 20 "actual" per period
            # Protocol: pick k from 1..80, count hits vs that period's actual.
            total += sum(1 for x in picked if x in r["actual_set"])
        if total >= obs_total:
            count += 1
    return (count + 1) / (PERM_ROUNDS + 1)


def main():
    periods = load_periods()
    names = ["s52", "data", "mp", "res", "s109"]
    configs = [list(c) for c in combinations(names, 2)] + [list(c) for c in combinations(names, 3)]

    results = []
    for combo in configs:
        cfg_name = "∩".join(combo)
        rows = evaluate_config(periods, combo)
        # attach actual sets for permutation
        by_period = {p["period"]: set(p["actual"]) for p in periods}
        for r in rows:
            r["actual_set"] = by_period[r["period"]]

        total_picked = sum(r["k"] for r in rows)
        total_hits = sum(r["hits"] for r in rows)
        exp = sum(per_period_moments(r["k"])[0] for r in rows)
        var = sum(per_period_moments(r["k"])[1] for r in rows)
        z = (total_hits - exp) / math.sqrt(var) if var > 0 else float("nan")

        rng = random.Random(SEED)
        p_perm = permutation_p(rows, total_hits, rng) if rows else float("nan")

        n_avail = 0  # periods where all referenced sources are present
        for p in periods:
            if all(source_set(p, s) is not None for s in combo):
                n_avail += 1

        results.append({
            "config": cfg_name,
            "sources": combo,
            "n_periods": len(rows),
            "n_periods_sources_available": n_avail,
            "n_skipped_empty_intersection": n_avail - len(rows),
            "total_picked": total_picked,
            "total_hits": total_hits,
            "expected_hits": round(exp, 3),
            "z": round(z, 3) if not math.isnan(z) else None,
            "p_perm": round(p_perm, 4) if not math.isnan(p_perm) else None,
            "mean_pool_size": round(total_picked / len(rows), 3) if rows else 0.0,
            "per_period": [
                {"period": r["period"], "k": r["k"], "hits": r["hits"]} for r in rows
            ],
        })

    out = {
        "family": "intersect",
        "protocol": {
            "null": "hypergeometric iid, E=k*20/80, Var=k*(20/80)*(60/80)*(80-k)/79",
            "permutation": f"{PERM_ROUNDS} rounds, uniform sample w/o replacement of k_t from 1..80, "
                           "p=(count(perm>=obs)+1)/(rounds+1), seed={}".format(SEED),
        },
        "n_configs": len(results),
        "results": results,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print(f"{'config':<18}{'n':>4}{'picked':>8}{'hits':>6}{'exp':>9}{'z':>8}{'p_perm':>9}{'meanK':>8}")
    for r in results:
        print(f"{r['config']:<18}{r['n_periods']:>4}{r['total_picked']:>8}{r['total_hits']:>6}"
              f"{r['expected_hits']:>9}{r['z'] if r['z'] is not None else 'nan':>8}"
              f"{r['p_perm'] if r['p_perm'] is not None else 'nan':>9}{r['mean_pool_size']:>8}")
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
