"""Stage125: can any selection rule beat random for keno8 "pick-5 hit-5"?

Pre-registered full-history walk-forward backtest. Each method produces one
5-number pick for period t using only periods < t, then we count how often it
hits 5-of-5 and 4-or-more. Significance is dual-reported:
  - hypergeometric theory null H(80,20; 5,k)
  - same-pipeline empirical null from >=2000 random_uniform replays

Bonferroni: 6 deterministic methods + stage52 == 7 methods x 2 metrics = 14
tests; threshold p < 0.05 / 14.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))

from methods import METHODS, PICK  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HISTORY_PATH = REPO / "data" / "raw" / "keno8_history.json"
ARCHIVE_GLOB = "reports/archive/*/stage52_decision.json"
OUTPUT_PATH = Path(__file__).parent / "selection_lift_results.json"

TOTAL_NUMBERS = 80
DRAWN_PER_PERIOD = 20
WARMUP_PERIODS = 20  # need a full window before deterministic methods run
NULL_REPLAYS = 2000
NULL_SEED = 2025
METHOD_SEED = 123
BONFERRONI_TESTS = 14
ALPHA = 0.05
MID4PLUS_MIN = 4


def hypergeom_pmf(k: int, n: int = PICK) -> float:
    """Exact P(pick n numbers, hit k) under H(80,20)."""
    return (
        math.comb(DRAWN_PER_PERIOD, k)
        * math.comb(TOTAL_NUMBERS - DRAWN_PER_PERIOD, n - k)
        / math.comb(TOTAL_NUMBERS, n)
    )


P_MID5 = hypergeom_pmf(PICK)
P_MID4PLUS = sum(hypergeom_pmf(k) for k in range(MID4PLUS_MIN, PICK + 1))


def load_chronological() -> list[dict]:
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    # file is newest-first; reverse to oldest-first
    return sorted(rows, key=lambda r: r["period"])


def count_hits(pick: list[int], drawn: set[int]) -> int:
    return len(set(pick) & drawn)


def run_method(method, draws: list[list[int]], rng: random.Random) -> tuple[int, int, int]:
    """Walk forward; return (n_periods, mid5_count, mid4plus_count)."""
    mid5 = mid4plus = n = 0
    for t in range(WARMUP_PERIODS, len(draws)):
        pick = method(draws[:t], rng)
        if len(set(pick)) != PICK:
            raise ValueError(f"method produced invalid pick: {pick}")
        hits = count_hits(pick, set(draws[t]))
        n += 1
        if hits == PICK:
            mid5 += 1
        if hits >= MID4PLUS_MIN:
            mid4plus += 1
    return n, mid5, mid4plus


def build_empirical_null(draws: list[list[int]]) -> dict:
    """Replay random_uniform NULL_REPLAYS times; collect mid5/mid4+ totals."""
    rng = random.Random(NULL_SEED)
    mid5_samples: list[int] = []
    mid4_samples: list[int] = []
    n_periods = 0
    for _ in range(NULL_REPLAYS):
        replay_rng = random.Random(rng.random())
        n_periods, mid5, mid4 = run_method(METHODS["random_uniform"], draws, replay_rng)
        mid5_samples.append(mid5)
        mid4_samples.append(mid4)
    return {
        "n_periods": n_periods,
        "mid5_mean": sum(mid5_samples) / NULL_REPLAYS,
        "mid5_var": _variance(mid5_samples),
        "mid5_samples": mid5_samples,
        "mid4_mean": sum(mid4_samples) / NULL_REPLAYS,
        "mid4_var": _variance(mid4_samples),
        "mid4_samples": mid4_samples,
    }


def _variance(xs: list[int]) -> float:
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / len(xs)


def z_theory(count: int, n: int, p: float) -> float:
    mean = n * p
    sd = math.sqrt(n * p * (1 - p))
    return (count - mean) / sd if sd > 0 else 0.0


def z_empirical(count: int, mean: float, var: float) -> float:
    sd = math.sqrt(var)
    return (count - mean) / sd if sd > 0 else 0.0


def p_two_sided_empirical(count: int, samples: list[int]) -> float:
    """MC p-value: fraction of null replays at least as extreme as observed."""
    mean = sum(samples) / len(samples)
    obs_dev = abs(count - mean)
    extreme = sum(1 for s in samples if abs(s - mean) >= obs_dev)
    return extreme / len(samples)


def load_stage52(periods_index: dict[str, int], draws: list[list[int]]):
    """Top-1 stage52 main ticket per archived target period present in history."""
    picks = []
    for path in sorted((REPO).glob(ARCHIVE_GLOB)):
        decision = json.loads(path.read_text(encoding="utf-8"))
        target = str(decision["target_period"])
        if target not in periods_index:
            continue
        main = decision.get("portfolio", {}).get("main") or []
        if not main:
            continue
        best = max(main, key=lambda m: m.get("verifier_score", 0))
        ticket = best.get("ticket")
        if not ticket or len(set(ticket)) != PICK:
            continue
        picks.append((target, sorted(ticket)))
    n = mid5 = mid4 = 0
    target_draws: list[set[int]] = []
    for target, ticket in picks:
        drawn = set(draws[periods_index[target]])
        target_draws.append(drawn)
        hits = count_hits(ticket, drawn)
        n += 1
        if hits == PICK:
            mid5 += 1
        if hits >= MID4PLUS_MIN:
            mid4 += 1
    return n, mid5, mid4, [p for p, _ in picks], target_draws


def small_n_null(target_draws: list[set[int]], replays: int = NULL_REPLAYS) -> dict:
    """Same-pipeline empirical null for the stage52 small sample.

    Replay: against the exact same target draws, draw `len(target_draws)`
    independent random_uniform 5-picks each round; collect mid5 / mid4+ totals.
    This is the correctly-scaled null for the few stage52 forward periods,
    avoiding the full-history scale mismatch.
    """
    rng = random.Random(NULL_SEED)
    mid5_samples: list[int] = []
    mid4_samples: list[int] = []
    for _ in range(replays):
        mid5 = mid4 = 0
        for drawn in target_draws:
            pick = set(rng.sample(range(1, TOTAL_NUMBERS + 1), PICK))
            hits = len(pick & drawn)
            if hits == PICK:
                mid5 += 1
            if hits >= MID4PLUS_MIN:
                mid4 += 1
        mid5_samples.append(mid5)
        mid4_samples.append(mid4)
    return {
        "mid5_mean": sum(mid5_samples) / replays,
        "mid5_var": _variance(mid5_samples),
        "mid5_samples": mid5_samples,
        "mid4_mean": sum(mid4_samples) / replays,
        "mid4_var": _variance(mid4_samples),
        "mid4_samples": mid4_samples,
    }
