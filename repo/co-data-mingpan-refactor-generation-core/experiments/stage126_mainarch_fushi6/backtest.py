"""Stage126: 240-period pre-registered backtest of 6-code fushi (xuan5) arms.

Each arm emits one 6-number set per OOS period. A set "hits mid4+" iff it shares
>=4 numbers with that period's authoritative 20-number draw; "hits mid5" iff >=5.

Significance is judged against an EMPIRICAL null (random6 replays through the same
pipeline), not the theoretical Hypergeometric closed form, to avoid the U-stat
coupling bias documented for same-window sliding features. The Hypergeometric value
is reported only as the analytic expectation cross-check.

Arms (all reported, none cherry-picked):
  random6              uniform 6-of-80 every period (empirical null engine)
  mainarch_top6        6 highest pool_scored strengths (core arm)
  mainarch_consensus6  6 numbers appearing in most of the 11 policy tickets
  mainarch_top6_neighbor  top-4 strengths + their strongest +/-1 neighbours (Stage125
                          negative control)
  pool_random6         random 6 drawn from that period's own candidate pool

Core question (verdict): does mainarch_top6 beat random6 by >2 sigma on mid4+, and
does it also beat pool_random6 (i.e. does in-pool RANKING carry signal beyond the
pool merely existing)? Bonferroni across 5 arms -> require p<0.01.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from typing import Callable

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(DIR, exist_ok=True)

DATASET_PATH = os.path.join(DIR, "dataset.json")
OUTPUT_PATH = os.path.join(DIR, "backtest_results.json")

KENO_TOTAL = 80
KENO_DRAWN = 20
SET_SIZE = 6
MID4_THRESHOLD = 4
MID5_THRESHOLD = 5
RANDOM_SEED = 123
N_REPLAYS = 5000
BONFERRONI_ALPHA = 0.01
NEIGHBOR_TOP_ANCHORS = 4


def _load_dataset() -> list[dict]:
    with open(DATASET_PATH, encoding="utf-8") as handle:
        return json.load(handle)["records"]


def _hypergeom(n: int, k: int) -> float:
    return math.comb(KENO_DRAWN, k) * math.comb(KENO_TOTAL - KENO_DRAWN, n - k) / math.comb(KENO_TOTAL, n)


def _theoretical_expectations(n_periods: int) -> dict[str, float]:
    p_mid4plus = sum(_hypergeom(SET_SIZE, k) for k in range(MID4_THRESHOLD, SET_SIZE + 1))
    p_mid5plus = sum(_hypergeom(SET_SIZE, k) for k in range(MID5_THRESHOLD, SET_SIZE + 1))
    return {
        "p_mid4plus_hypergeom": p_mid4plus,
        "p_mid5plus_hypergeom": p_mid5plus,
        "mid4plus_expected": n_periods * p_mid4plus,
        "mid5plus_expected": n_periods * p_mid5plus,
    }


def _scored_top6(record: dict) -> list[int]:
    """Top-6 numbers by main-arch strength; ties broken by ascending number id."""
    scored = {int(num): val for num, val in record["pool_scored"].items()}
    ranked = sorted(scored, key=lambda num: (-scored[num], num))
    return ranked[:SET_SIZE]


def _consensus_top6(record: dict) -> list[int]:
    """Top-6 by raw appearance count across the 11 policy tickets (no score weight)."""
    counts: Counter[int] = Counter()
    for entry in record["per_policy"]:
        counts.update(int(n) for n in entry["ticket"])
    ranked = sorted(counts, key=lambda num: (-counts[num], num))
    return ranked[:SET_SIZE]


def _neighbor_fill6(record: dict) -> list[int]:
    """Top-4 strengths, then add each anchor's strongest +/-1 neighbour until 6.

    Neighbour strength is taken from pool_scored when present, else 0 (a neighbour
    outside the pool still counts as a chosen number but contributes no signal).
    """
    scored = {int(num): val for num, val in record["pool_scored"].items()}
    ranked = sorted(scored, key=lambda num: (-scored[num], num))
    chosen = list(ranked[:NEIGHBOR_TOP_ANCHORS])
    candidates: list[int] = []
    for anchor in chosen:
        for delta in (-1, 1):
            neighbour = anchor + delta
            if 1 <= neighbour <= KENO_TOTAL:
                candidates.append(neighbour)
    candidates.sort(key=lambda num: (-scored.get(num, 0.0), num))
    for neighbour in candidates:
        if len(chosen) >= SET_SIZE:
            break
        if neighbour not in chosen:
            chosen.append(neighbour)
    # Fall back to next-strongest pool numbers if neighbours could not fill 6.
    for num in ranked:
        if len(chosen) >= SET_SIZE:
            break
        if num not in chosen:
            chosen.append(num)
    return chosen[:SET_SIZE]


def _hits_per_period(records: list[dict], chooser: Callable[[dict], list[int]]) -> np.ndarray:
    """Return the per-period overlap count j = |chosen6 ∩ draw20| for a deterministic arm."""
    overlaps = np.empty(len(records), dtype=np.int64)
    for idx, record in enumerate(records):
        chosen = chooser(record)
        if len(set(chosen)) != SET_SIZE:
            raise ValueError(f"period {record['period']} arm produced {len(set(chosen))} unique numbers")
        draw = set(record["draw20"])
        overlaps[idx] = len(draw.intersection(chosen))
    return overlaps


def _deterministic_summary(overlaps: np.ndarray) -> dict[str, int]:
    return {
        "mid4plus_count": int((overlaps >= MID4_THRESHOLD).sum()),
        "mid5_count": int((overlaps >= MID5_THRESHOLD).sum()),
    }


def _replay_random_universe(records: list[dict], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Empirical null #1: 6-of-80 uniform each period, N_REPLAYS independent passes.

    Returns the per-replay totals of mid4+ and mid5 across the 240 periods.
    """
    draws = [np.array(r["draw20"], dtype=np.int64) for r in records]
    mid4 = np.empty(N_REPLAYS, dtype=np.int64)
    mid5 = np.empty(N_REPLAYS, dtype=np.int64)
    for replay in range(N_REPLAYS):
        overlaps = np.empty(len(records), dtype=np.int64)
        for idx, draw in enumerate(draws):
            chosen = rng.choice(KENO_TOTAL, size=SET_SIZE, replace=False) + 1
            overlaps[idx] = np.isin(chosen, draw).sum()
        mid4[replay] = (overlaps >= MID4_THRESHOLD).sum()
        mid5[replay] = (overlaps >= MID5_THRESHOLD).sum()
    return {"mid4plus": mid4, "mid5": mid5}


def _replay_pool_universe(records: list[dict], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Empirical null #2: random 6 from each period's OWN pool, N_REPLAYS passes.

    Isolates "pool-only" information: if mainarch_top6 beats THIS null too, the
    extra edge must come from in-pool ranking, not from the pool's membership.
    """
    pools = [np.array(r["pool"], dtype=np.int64) for r in records]
    draws = [set(r["draw20"]) for r in records]
    mid4 = np.empty(N_REPLAYS, dtype=np.int64)
    mid5 = np.empty(N_REPLAYS, dtype=np.int64)
    for replay in range(N_REPLAYS):
        overlaps = np.empty(len(records), dtype=np.int64)
        for idx, pool in enumerate(pools):
            chosen = rng.choice(pool, size=SET_SIZE, replace=False)
            overlaps[idx] = len(draws[idx].intersection(chosen.tolist()))
        mid4[replay] = (overlaps >= MID4_THRESHOLD).sum()
        mid5[replay] = (overlaps >= MID5_THRESHOLD).sum()
    return {"mid4plus": mid4, "mid5": mid5}


def _z_and_p(observed: int, null_totals: np.ndarray) -> dict[str, float]:
    """z from empirical null mean/std; two-sided MC p (proportion as-or-more extreme)."""
    mean = float(null_totals.mean())
    std = float(null_totals.std(ddof=1))
    z = (observed - mean) / std if std > 0 else float("nan")
    deviation = abs(observed - mean)
    n = null_totals.size
    extreme = int((np.abs(null_totals - mean) >= deviation).sum())
    p_two_sided = (extreme + 1) / (n + 1)
    return {
        "null_mean": mean,
        "null_std": std,
        "z": z,
        "p_two_sided": p_two_sided,
    }


def _build_arm_result(
    name: str,
    overlaps: np.ndarray,
    null_random: dict[str, np.ndarray],
    null_pool: dict[str, np.ndarray],
    theory: dict[str, float],
) -> dict:
    summary = _deterministic_summary(overlaps)
    stats_random = _z_and_p(summary["mid4plus_count"], null_random["mid4plus"])
    stats_pool = _z_and_p(summary["mid4plus_count"], null_pool["mid4plus"])
    stats_mid5 = _z_and_p(summary["mid5_count"], null_random["mid5"])
    return {
        "name": name,
        "n_periods": int(overlaps.size),
        "overlap_histogram": {str(k): int((overlaps == k).sum()) for k in range(SET_SIZE + 1)},
        "mid4plus_count": summary["mid4plus_count"],
        "mid4plus_expected": theory["mid4plus_expected"],
        "mid4plus_vs_random6": stats_random,
        "mid4plus_vs_pool_random6": stats_pool,
        "z_mid4plus": stats_random["z"],
        "p_mid4plus": stats_random["p_two_sided"],
        "mid5_count": summary["mid5_count"],
        "mid5_expected": theory["mid5plus_expected"],
        "mid5_vs_random6": stats_mid5,
        "mid5_sample_note": (
            f"mid5 expected ~{theory['mid5plus_expected']:.2f} over 240 periods; sample too sparse "
            "to declare significance (one stray jackpot dominates)."
        ),
    }


def _self_null_result(name: str, null: dict[str, np.ndarray], theory: dict[str, float]) -> dict:
    """Report a random arm against its own empirical null (z~0 by construction)."""
    mid4_mean = float(null["mid4plus"].mean())
    mid5_mean = float(null["mid5"].mean())
    return {
        "name": name,
        "n_periods": 240,
        "mid4plus_count": int(round(mid4_mean)),
        "mid4plus_empirical_mean": mid4_mean,
        "mid4plus_empirical_std": float(null["mid4plus"].std(ddof=1)),
        "mid4plus_expected": theory["mid4plus_expected"],
        "z_mid4plus": 0.0,
        "p_mid4plus": 1.0,
        "mid5_count": int(round(mid5_mean)),
        "mid5_empirical_mean": mid5_mean,
        "mid5_expected": theory["mid5plus_expected"],
        "note": f"{N_REPLAYS} replays; this IS the empirical null engine for the deterministic arms.",
    }


def run() -> dict:
    records = _load_dataset()
    n_periods = len(records)
    theory = _theoretical_expectations(n_periods)

    rng = np.random.default_rng(RANDOM_SEED)
    null_random = _replay_random_universe(records, rng)
    null_pool = _replay_pool_universe(records, rng)

    deterministic_arms = {
        "mainarch_top6": _scored_top6,
        "mainarch_consensus6": _consensus_top6,
        "mainarch_top6_neighbor": _neighbor_fill6,
    }

    arms = [_self_null_result("random6", null_random, theory)]
    for name, chooser in deterministic_arms.items():
        overlaps = _hits_per_period(records, chooser)
        arms.append(_build_arm_result(name, overlaps, null_random, null_pool, theory))
    arms.append(_self_null_result("pool_random6", null_pool, theory))

    payload = {
        "meta": {
            "n_periods": n_periods,
            "set_size": SET_SIZE,
            "stake_per_fushi6": SET_SIZE * 2,
            "n_replays_empirical_null": N_REPLAYS,
            "random_seed": RANDOM_SEED,
            "bonferroni_alpha": BONFERRONI_ALPHA,
            "n_arms": len(arms),
            "hypergeom_check": {
                "p_mid4plus": theory["p_mid4plus_hypergeom"],
                "p_mid5plus": theory["p_mid5plus_hypergeom"],
                "mid4plus_expected": theory["mid4plus_expected"],
                "mid5plus_expected": theory["mid5plus_expected"],
            },
        },
        "arms": arms,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    result = run()
    for arm in result["arms"]:
        print(
            arm["name"],
            "mid4+=", arm["mid4plus_count"],
            "(exp", round(arm["mid4plus_expected"], 2), ")",
            "z=", round(arm.get("z_mid4plus", 0.0), 3),
            "p=", round(arm.get("p_mid4plus", 1.0), 5),
            "mid5=", arm["mid5_count"],
        )
        if "mid4plus_vs_pool_random6" in arm:
            vp = arm["mid4plus_vs_pool_random6"]
            print("    vs pool_random6: z=", round(vp["z"], 3), "p=", round(vp["p_two_sided"], 5))
    print("output:", OUTPUT_PATH)
