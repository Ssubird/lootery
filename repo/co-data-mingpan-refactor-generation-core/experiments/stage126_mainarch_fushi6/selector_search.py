"""Stage126: selector-rule search for 6-code fushi inside the main-arch pool.

Question: within the action "pick 6 codes from the GBM pool", does any selection
rule make the 6-code fushi-5 hit 4+ more often than RANDOM selection from the
SAME pool? The empirical null is random-6-from-pool (per period), which isolates
pool-internal ranking edge from the (already-proven, Stage74) pool-existence edge.
"""

import json
import math
import os
import random
from collections import Counter

DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(DIR, "dataset.json")
RESULTS_PATH = os.path.join(DIR, "selector_results.json")

FUSHI_SIZE = 6
MID4_THRESHOLD = 4
MID5_THRESHOLD = 5
N_LOWFREQ = 2
N_TOP_FOR_LOWFREQ = 4
N_TOP_FOR_SPREAD = 3
N_SPREAD = 3
MC_ITERS = 200_000
RNG_SEED = 20260613
KENO_MAX = 80
N_ZONES = N_SPREAD


def load_records():
    with open(DATASET_PATH, encoding="utf-8") as fh:
        return json.load(fh)["records"]


def consensus_counts(record):
    """How many of the 11 policy tickets include each pool number."""
    cnt = Counter()
    for play in record["per_policy"]:
        for num in play["ticket"]:
            cnt[num] += 1
    return cnt


def sort_by_score(record):
    """Pool numbers sorted by GBM score desc, number asc as deterministic tiebreak."""
    scored = record["pool_scored"]
    return sorted(record["pool"], key=lambda n: (-scored[str(n)], n))


def pick_score_top6(record):
    return sort_by_score(record)[:FUSHI_SIZE]


def pick_count_top6(record):
    cnt = consensus_counts(record)
    scored = record["pool_scored"]
    ordered = sorted(record["pool"], key=lambda n: (-cnt[n], -scored[str(n)], n))
    return ordered[:FUSHI_SIZE]


def pick_score_top4_plus_2lowfreq(record):
    cnt = consensus_counts(record)
    by_score = sort_by_score(record)
    top = by_score[:N_TOP_FOR_LOWFREQ]
    remaining = [n for n in record["pool"] if n not in top]
    low_freq = sorted(remaining, key=lambda n: (cnt[n], n))[:N_LOWFREQ]
    return top + low_freq


def pick_score_top3_plus_3spread(record):
    by_score = sort_by_score(record)
    top = by_score[:N_TOP_FOR_SPREAD]
    remaining = [n for n in record["pool"] if n not in top]
    spread = greedy_spread(top, remaining, N_SPREAD)
    return top + spread


def greedy_spread(seed, candidates, k):
    """Greedily add candidates maximizing min-distance to already-selected numbers."""
    chosen = []
    pool = list(candidates)
    while pool and len(chosen) < k:
        reference = seed + chosen
        best = max(pool, key=lambda n: (min(abs(n - r) for r in reference), n))
        chosen.append(best)
        pool.remove(best)
    return chosen


def pick_union_first6(record):
    return sorted(record["pool"])[:FUSHI_SIZE]


SELECTORS = {
    "score_top6": pick_score_top6,
    "count_top6": pick_count_top6,
    "score_top4_plus_2lowfreq": pick_score_top4_plus_2lowfreq,
    "score_top3_plus_3spread": pick_score_top3_plus_3spread,
    "union_first6": pick_union_first6,
}


def fushi_hits(six_codes, draw_set):
    return len(set(six_codes) & draw_set)


def observed_counts(records, selector):
    mid4 = mid5 = 0
    for rec in records:
        codes = selector(rec)
        hits = fushi_hits(codes, set(rec["draw20"]))
        mid4 += hits >= MID4_THRESHOLD
        mid5 += hits >= MID5_THRESHOLD
    return mid4, mid5


def empirical_null(records, rng):
    """Per-period random 6-from-pool; returns (mid4_dist, mid5_dist) over MC iters."""
    pools = [(rec["pool"], set(rec["draw20"])) for rec in records]
    mid4_dist = [0] * MC_ITERS
    mid5_dist = [0] * MC_ITERS
    for it in range(MC_ITERS):
        m4 = m5 = 0
        for pool, draw in pools:
            codes = rng.sample(pool, FUSHI_SIZE)
            hits = len(set(codes) & draw)
            m4 += hits >= MID4_THRESHOLD
            m5 += hits >= MID5_THRESHOLD
        mid4_dist[it] = m4
        mid5_dist[it] = m5
    return mid4_dist, mid5_dist


def z_and_p(observed, dist):
    mean = sum(dist) / len(dist)
    var = sum((x - mean) ** 2 for x in dist) / len(dist)
    std = math.sqrt(var)
    z = (observed - mean) / std if std > 0 else 0.0
    p = sum(1 for x in dist if x >= observed) / len(dist)
    return mean, std, z, p


def hypergeom_pmf(big, drawn, pick, want):
    return (
        math.comb(drawn, want)
        * math.comb(big - drawn, pick - want)
        / math.comb(big, pick)
    )


def random6_from_80_baseline():
    """Theoretical iid reference for a true random 6-code fushi (not pool-restricted)."""
    p4plus = sum(hypergeom_pmf(KENO_MAX, 20, FUSHI_SIZE, k) for k in (4, 5, 6))
    p5plus = sum(hypergeom_pmf(KENO_MAX, 20, FUSHI_SIZE, k) for k in (5, 6))
    return p4plus, p5plus


def main():
    os.makedirs(DIR, exist_ok=True)
    records = load_records()
    rng = random.Random(RNG_SEED)
    mid4_dist, mid5_dist = empirical_null(records, rng)

    null4_mean = sum(mid4_dist) / len(mid4_dist)
    null5_mean = sum(mid5_dist) / len(mid5_dist)
    p4_iid, p5_iid = random6_from_80_baseline()

    selectors = []
    for name, fn in SELECTORS.items():
        mid4, mid5 = observed_counts(records, fn)
        _, std4, z4, p4 = z_and_p(mid4, mid4_dist)
        _, std5, z5, p5 = z_and_p(mid5, mid5_dist)
        selectors.append({
            "name": name,
            "mid4plus_count": mid4,
            "z_mid4plus": round(z4, 4),
            "p_mid4plus": round(p4, 6),
            "mid5_count": mid5,
            "z_mid5": round(z5, 4),
            "p_mid5": round(p5, 6),
        })

    selectors.sort(key=lambda s: (-s["mid4plus_count"], -s["z_mid4plus"]))
    best = max(selectors, key=lambda s: (s["mid4plus_count"], s["z_mid4plus"]))

    out = {
        "meta": {
            "n_periods": len(records),
            "fushi_size": FUSHI_SIZE,
            "fushi_cost_yuan": FUSHI_SIZE * 2,
            "mc_iters": MC_ITERS,
            "rng_seed": RNG_SEED,
            "null_definition": "per-period random 6-from-pool (isolates pool-internal ranking from pool existence)",
            "null4_mean": round(null4_mean, 4),
            "null4_std": round(math.sqrt(sum((x - null4_mean) ** 2 for x in mid4_dist) / len(mid4_dist)), 4),
            "null5_mean": round(null5_mean, 4),
            "random6_from80_iid": {
                "p_mid4plus_per_period": round(p4_iid, 6),
                "expected_mid4plus_240p": round(p4_iid * len(records), 3),
                "p_mid5_per_period": round(p5_iid, 6),
                "expected_mid5_240p": round(p5_iid * len(records), 3),
            },
            "mid5_sample_note": (
                "mid5 is structurally sparse (iid expects ~0.77 periods over 240); "
                "any mid5 z/p is sample-insufficient and must not be treated as actionable."
            ),
        },
        "selectors": selectors,
        "best": best["name"],
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
