"""Stage123 retrospective fusion — family: all-source vote consensus.

Protocol (fixed):
- Hypergeometric iid null: E[h]=k*20/80, Var[h]=k*(20/80)*(60/80)*((80-k)/79).
- Permutation test: 2000 rounds, per period draw k_t numbers from 1..80
  without replacement, p_perm=(count(perm_total>=obs)+1)/2001, seed=123.
- Per period use only sources present that period; skip period if k_t=0.
"""
import json
import math
import random
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DATASET_PATH = "F:/桌面/彩票预测/co-llm/experiments/stage123_retrospective_fusion/dataset.json"
RESULTS_PATH = "F:/桌面/彩票预测/co-llm/experiments/stage123_retrospective_fusion/family_vote_results.json"

N_TOTAL = 80
N_DRAWN = 20
PERM_ROUNDS = 2000
PERM_SEED = 123

ALL_SOURCES = (
    "stage52_main_union",
    "line_data_pool12",
    "line_mingpan_pool12",
    "line_residual_pool12",
    "stage109_primary_union",
)
THREE_LINE_SOURCES = (
    "line_data_pool12",
    "line_mingpan_pool12",
    "line_residual_pool12",
)

CONFIGS = (
    {"name": "all_sources_vote_ge2", "sources": ALL_SOURCES, "min_votes": 2},
    {"name": "all_sources_vote_ge3", "sources": ALL_SOURCES, "min_votes": 3},
    {"name": "all_sources_vote_ge4", "sources": ALL_SOURCES, "min_votes": 4},
    {"name": "all_sources_vote_ge5", "sources": ALL_SOURCES, "min_votes": 5},
    {"name": "three_lines_vote_ge2", "sources": THREE_LINE_SOURCES, "min_votes": 2},
    {"name": "three_lines_vote_ge3", "sources": THREE_LINE_SOURCES, "min_votes": 3},
)


def pick_by_vote(period, sources, min_votes):
    """Return (picked_set, m_sources_present) for one period."""
    votes = {}
    m_present = 0
    for src in sources:
        pool = period.get(src)
        if not pool:
            continue
        m_present += 1
        for num in set(pool):
            votes[num] = votes.get(num, 0) + 1
    picked = sorted(n for n, v in votes.items() if v >= min_votes)
    return picked, m_present


def hypergeom_moments(k):
    p = N_DRAWN / N_TOTAL
    mean = k * p
    var = k * p * (1 - p) * ((N_TOTAL - k) / (N_TOTAL - 1))
    return mean, var


def evaluate_config(periods, cfg):
    rows = []
    for per in periods:
        picked, m_present = pick_by_vote(per, cfg["sources"], cfg["min_votes"])
        if not picked:
            rows.append({"period": per["period"], "m_sources": m_present,
                         "k": 0, "hits": None, "skipped": True})
            continue
        actual = set(per["actual"])
        hits = len(actual.intersection(picked))
        rows.append({"period": per["period"], "m_sources": m_present,
                     "k": len(picked), "hits": hits, "picked": picked,
                     "skipped": False})
    return rows


def permutation_pvalue(period_specs, obs_total):
    """period_specs: list of (k_t, actual_set). Random picks vs real draws."""
    rng = random.Random(PERM_SEED)
    universe = list(range(1, N_TOTAL + 1))
    count_ge = 0
    for _ in range(PERM_ROUNDS):
        total = 0
        for k, actual in period_specs:
            picked = rng.sample(universe, k)
            total += sum(1 for n in picked if n in actual)
        if total >= obs_total:
            count_ge += 1
    return (count_ge + 1) / (PERM_ROUNDS + 1)


def summarize(cfg, rows, actual_by_period):
    used = [r for r in rows if not r["skipped"]]
    k_list = [r["k"] for r in used]
    total_hits = sum(r["hits"] for r in used)
    total_picked = sum(k_list)
    exp = sum(hypergeom_moments(k)[0] for k in k_list)
    var = sum(hypergeom_moments(k)[1] for k in k_list)
    z = (total_hits - exp) / math.sqrt(var) if var > 0 else float("nan")
    specs = [(r["k"], actual_by_period[r["period"]]) for r in used]
    p_perm = permutation_pvalue(specs, total_hits) if specs else float("nan")
    return {
        "config": cfg["name"],
        "sources": list(cfg["sources"]),
        "min_votes": cfg["min_votes"],
        "n_periods": len(used),
        "n_periods_skipped": len(rows) - len(used),
        "total_picked": total_picked,
        "total_hits": total_hits,
        "expected_hits": round(exp, 3),
        "variance": round(var, 3),
        "z": round(z, 3),
        "p_perm": round(p_perm, 6),
        "mean_pool_size": round(total_picked / len(used), 3) if used else 0.0,
        "per_period": rows,
    }


def main():
    with open(DATASET_PATH, encoding="utf-8") as f:
        periods = json.load(f)["periods"]
    print(f"loaded {len(periods)} periods")
    actual_by_period = {p["period"]: frozenset(p["actual"]) for p in periods}
    results = [
        summarize(cfg, evaluate_config(periods, cfg), actual_by_period)
        for cfg in CONFIGS
    ]
    out = {
        "family": "all_source_vote_consensus",
        "protocol": {
            "null": "hypergeometric iid, z=sum(h-E)/sqrt(sum Var)",
            "perm_rounds": PERM_ROUNDS,
            "perm_seed": PERM_SEED,
            "p_perm": "(count(perm_total>=obs)+1)/(rounds+1)",
        },
        "results": results,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for r in results:
        print(f"{r['config']}: n={r['n_periods']} picked={r['total_picked']} "
              f"hits={r['total_hits']} exp={r['expected_hits']} "
              f"z={r['z']} p_perm={r['p_perm']} mean_k={r['mean_pool_size']}")


if __name__ == "__main__":
    main()
