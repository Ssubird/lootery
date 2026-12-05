"""Stage151: pairwise-overlap nibble simulation optimizer."""

from __future__ import annotations

import itertools
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import mean
from typing import Mapping, Sequence

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
STAGE145_DIR = ROOT / "experiments" / "stage145_random_space_lab"
STAGE147_DIR = ROOT / "experiments" / "stage147_temporal_rule_stress"
sys.path.insert(0, str(STAGE145_DIR))
sys.path.insert(0, str(STAGE147_DIR))

from rule_selectors import POOL_SIZE, union_numbers  # noqa: E402

sys.path.remove(str(STAGE147_DIR))
import run as s145  # noqa: E402

DIR = Path(__file__).resolve().parent
RESULT_PATH = DIR / "overlap_nibble_simopt.json"
SUMMARY_PATH = DIR / "summary.md"

TICKET_SIZE = 6
TICKET_BUDGET = 6
PAIR_SIZE = 2
TRIPLE_SIZE = 3
MIN_TRAIN_PERIODS = 8
RANDOM_SEED = 2026151
RANDOM_PORTFOLIOS = 800
NIBBLE_TRIALS = 18
TOP_CHOICE_COUNT = 16
SIM_OUTCOME_COUNT = 320
SMOOTH_HIT_COUNT = 0.50
TARGET_OVERLAPS = (2, 3, 4)
GE3 = 3
GE4 = 4
GE5 = 5
GE3_WEIGHT = 0.18
GE4_WEIGHT = 0.46
GE5_WEIGHT = 0.70
OVERLAP_VAR_WEIGHT = 0.018
BALANCE_WEIGHT = 0.012
ALL_INDEXES = tuple(range(POOL_SIZE))
ALL_TICKETS = tuple(itertools.combinations(ALL_INDEXES, TICKET_SIZE))
ALL_TICKET_MASKS = tuple(sum(1 << index for index in ticket) for ticket in ALL_TICKETS)
OUTCOME_MASKS_BY_HIT = tuple(
    tuple(sum(1 << index for index in combo) for combo in itertools.combinations(ALL_INDEXES, hit_count))
    for hit_count in range(POOL_SIZE + 1)
)


@dataclass(frozen=True)
class PortfolioEval:
    period: str
    patterns: tuple[tuple[int, ...], ...]
    tickets: tuple[tuple[int, ...], ...]
    max_hits: int
    avg_hits: float
    random_avg_max_hits: float


def main() -> None:
    cases = s145.load_cases(s145.load_draws())
    if len(cases) <= MIN_TRAIN_PERIODS:
        raise ValueError(f"need more than {MIN_TRAIN_PERIODS} cases, got {len(cases)}")
    payload = {
        "stage": "stage151_overlap_nibble_simopt",
        "scope": "low_intersection_pool12_ticket6",
        "paper_basis": "pairwise-overlap balance plus randomized nibble simulation optimization",
        "periods": [case.period for case in cases],
        "walk_forward": walk_forward(cases),
        "static_designs": static_designs(cases),
        "current": current_payload(cases),
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def low_intersection_pool(case: s145.PeriodCase) -> tuple[int, ...]:
    both = set(case.fusion_pool12) & set(case.residual_pool12)
    return tuple(sorted(union_numbers(case), key=lambda number: (number not in both, number))[:POOL_SIZE])


def hit_mask(case: s145.PeriodCase, pool: tuple[int, ...]) -> int:
    mask = 0
    for index, number in enumerate(pool):
        if number in case.actual:
            mask |= 1 << index
    return mask


def manual_spread_patterns() -> tuple[tuple[int, ...], ...]:
    return (
        (0, 1, 2, 3, 4, 5),
        (6, 7, 8, 9, 10, 11),
        (0, 2, 4, 6, 8, 10),
        (1, 3, 5, 7, 9, 11),
        (0, 1, 6, 7, 8, 9),
        (2, 3, 4, 5, 10, 11),
    )


@lru_cache(maxsize=8)
def coverage_patterns(subset_size: int) -> tuple[tuple[int, ...], ...]:
    selected: list[tuple[int, ...]] = []
    covered: set[tuple[int, ...]] = set()
    remaining = set(ALL_TICKETS)
    while len(selected) < TICKET_BUDGET:
        best = max(remaining, key=lambda combo: coverage_key(combo, covered, subset_size))
        selected.append(best)
        covered.update(itertools.combinations(best, subset_size))
        remaining.remove(best)
    return tuple(selected)


def coverage_key(
    combo: tuple[int, ...],
    covered: set[tuple[int, ...]],
    subset_size: int,
) -> tuple[int, int]:
    new_count = sum(subset not in covered for subset in itertools.combinations(combo, subset_size))
    return new_count, -sum(combo)


def walk_forward(cases: list[s145.PeriodCase]) -> dict[str, object]:
    design_rows = {"nibble": [], "manual_spread": [], "pair_cover": [], "triple_cover": []}
    for index in range(MIN_TRAIN_PERIODS, len(cases)):
        train = cases[:index]
        test = cases[index]
        designs = walk_designs(train, index)
        for name, patterns in designs.items():
            design_rows[name].append(evaluate_actual(test, patterns))
    return {name: summarize_eval_rows(rows) for name, rows in design_rows.items()}


def walk_designs(train: list[s145.PeriodCase], seed_index: int) -> dict[str, tuple[tuple[int, ...], ...]]:
    hit_weights = empirical_hit_weights(train)
    return {
        "nibble": fit_nibble_portfolio(hit_weights, seed=RANDOM_SEED + seed_index),
        "manual_spread": manual_spread_patterns(),
        "pair_cover": coverage_patterns(PAIR_SIZE),
        "triple_cover": coverage_patterns(TRIPLE_SIZE),
    }


def empirical_hit_weights(cases: list[s145.PeriodCase]) -> tuple[float, ...]:
    counts = [SMOOTH_HIT_COUNT] * (POOL_SIZE + 1)
    for case in cases:
        pool = low_intersection_pool(case)
        counts[(hit_mask(case, pool)).bit_count()] += 1.0
    total = sum(counts)
    return tuple(count / total for count in counts)


def fit_nibble_portfolio(hit_weights: tuple[float, ...], *, seed: int) -> tuple[tuple[int, ...], ...]:
    rng = random.Random(seed)
    outcomes = sample_outcomes(hit_weights, rng)
    candidates = []
    for target_overlap in TARGET_OVERLAPS:
        for _ in range(NIBBLE_TRIALS):
            masks = nibble_masks(rng, target_overlap)
            candidates.append((portfolio_sim_score(masks, outcomes), masks))
    best_masks = max(candidates, key=lambda row: row[0])[1]
    return masks_to_patterns(best_masks)


def sample_outcomes(hit_weights: tuple[float, ...], rng: random.Random) -> tuple[int, ...]:
    outcomes = []
    for _ in range(SIM_OUTCOME_COUNT):
        hit_count = weighted_hit_count(hit_weights, rng.random())
        choices = OUTCOME_MASKS_BY_HIT[hit_count]
        outcomes.append(rng.choice(choices))
    return tuple(outcomes)


def weighted_hit_count(hit_weights: tuple[float, ...], draw: float) -> int:
    cumulative = 0.0
    for hit_count, weight in enumerate(hit_weights):
        cumulative += weight
        if draw <= cumulative:
            return hit_count
    return len(hit_weights) - 1


def nibble_masks(rng: random.Random, target_overlap: int) -> tuple[int, ...]:
    selected: list[int] = []
    covered_triples: set[int] = set()
    remaining = list(ALL_TICKET_MASKS)
    while len(selected) < TICKET_BUDGET:
        ranked = sorted(
            remaining,
            key=lambda mask: nibble_key(mask, selected, target_overlap, covered_triples=covered_triples),
            reverse=True,
        )
        choice_pool = ranked[:TOP_CHOICE_COUNT]
        chosen = rng.choice(choice_pool)
        selected.append(chosen)
        covered_triples.update(bit_subsets(chosen, TRIPLE_SIZE))
        remaining.remove(chosen)
    return tuple(selected)


def nibble_key(
    mask: int,
    selected: list[int],
    target_overlap: int,
    *,
    covered_triples: set[int],
) -> tuple[float, int]:
    if not selected:
        return (0.0, -mask)
    overlaps = [(mask & item).bit_count() for item in selected]
    balance = -sum((overlap - target_overlap) ** PAIR_SIZE for overlap in overlaps)
    triple_gain = sum(subset not in covered_triples for subset in bit_subsets(mask, TRIPLE_SIZE))
    return (balance + triple_gain * BALANCE_WEIGHT, -mask)


def bit_subsets(mask: int, subset_size: int) -> list[int]:
    indexes = [index for index in ALL_INDEXES if mask & (1 << index)]
    return [sum(1 << index for index in combo) for combo in itertools.combinations(indexes, subset_size)]


def portfolio_score(masks: tuple[int, ...], hit_weights: tuple[float, ...]) -> float:
    scenario = sum(hit_weights[hits] * scenario_score(masks, hits) for hits in range(POOL_SIZE + 1))
    return scenario - overlap_variance(masks) * OVERLAP_VAR_WEIGHT


def portfolio_sim_score(masks: tuple[int, ...], outcomes: tuple[int, ...]) -> float:
    values = [max_hit_against(masks, outcome) for outcome in outcomes]
    scenario = (
        mean(values)
        + mean(value >= GE3 for value in values) * GE3_WEIGHT
        + mean(value >= GE4 for value in values) * GE4_WEIGHT
        + mean(value >= GE5 for value in values) * GE5_WEIGHT
    )
    return scenario - overlap_variance(masks) * OVERLAP_VAR_WEIGHT


@lru_cache(maxsize=30000)
def scenario_score(masks: tuple[int, ...], hit_count: int) -> float:
    outcomes = OUTCOME_MASKS_BY_HIT[hit_count]
    if not outcomes:
        return 0.0
    values = [max_hit_against(masks, outcome) for outcome in outcomes]
    return (
        mean(values)
        + mean(value >= GE3 for value in values) * GE3_WEIGHT
        + mean(value >= GE4 for value in values) * GE4_WEIGHT
        + mean(value >= GE5 for value in values) * GE5_WEIGHT
    )


def max_hit_against(masks: tuple[int, ...], outcome: int) -> int:
    return max((mask & outcome).bit_count() for mask in masks)


def overlap_variance(masks: tuple[int, ...]) -> float:
    overlaps = overlap_values(masks)
    avg = mean(overlaps)
    return mean((value - avg) ** PAIR_SIZE for value in overlaps)


def overlap_values(masks: tuple[int, ...]) -> list[int]:
    return [(left & right).bit_count() for left, right in itertools.combinations(masks, PAIR_SIZE)]


def masks_to_patterns(masks: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(index for index in ALL_INDEXES if mask & (1 << index)) for mask in masks)


def patterns_to_masks(patterns: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    return tuple(sum(1 << index for index in pattern) for pattern in patterns)


def evaluate_actual(case: s145.PeriodCase, patterns: tuple[tuple[int, ...], ...]) -> PortfolioEval:
    pool = low_intersection_pool(case)
    masks = patterns_to_masks(patterns)
    actual = hit_mask(case, pool)
    hits = [(mask & actual).bit_count() for mask in masks]
    return PortfolioEval(
        period=case.period,
        patterns=patterns,
        tickets=tickets_from_patterns(pool, patterns),
        max_hits=max(hits),
        avg_hits=mean(hits),
        random_avg_max_hits=random_baseline(case, pool),
    )


def tickets_from_patterns(
    pool: tuple[int, ...],
    patterns: Sequence[tuple[int, ...]],
) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(pool[index] for index in pattern) for pattern in patterns)


def random_baseline(case: s145.PeriodCase, pool: tuple[int, ...]) -> float:
    actual = hit_mask(case, pool)
    return random_baseline_cached(case.period, pool, actual)


@lru_cache(maxsize=200)
def random_baseline_cached(period: str, pool: tuple[int, ...], actual: int) -> float:
    rng = random.Random(f"{RANDOM_SEED}:{period}:{pool}")
    values = []
    for _ in range(RANDOM_PORTFOLIOS):
        masks = rng.sample(ALL_TICKET_MASKS, TICKET_BUDGET)
        values.append(max((mask & actual).bit_count() for mask in masks))
    return mean(values)


def summarize_eval_rows(rows: list[PortfolioEval]) -> dict[str, object]:
    max_hits = [row.max_hits for row in rows]
    lift = [row.max_hits - row.random_avg_max_hits for row in rows]
    return {
        "n": len(rows),
        "avg_max_hits": round(mean(max_hits), 4),
        "avg_lift_vs_random": round(mean(lift), 4),
        "ge3": sum(hit >= GE3 for hit in max_hits),
        "ge4": sum(hit >= GE4 for hit in max_hits),
        "ge5": sum(hit >= GE5 for hit in max_hits),
        "exact": dict(sorted(Counter(max_hits).items())),
    }


def static_designs(cases: list[s145.PeriodCase]) -> dict[str, object]:
    rows = {}
    hit_weights = empirical_hit_weights(cases)
    for name, patterns in named_static_patterns().items():
        masks = patterns_to_masks(patterns)
        rows[name] = {
            "patterns": patterns_to_lists(patterns),
            "overlap": overlap_payload(masks),
            "scenario_score": round(portfolio_score(masks, hit_weights), 6),
        }
    return rows


def named_static_patterns() -> dict[str, tuple[tuple[int, ...], ...]]:
    return {
        "manual_spread": manual_spread_patterns(),
        "pair_cover": coverage_patterns(PAIR_SIZE),
        "triple_cover": coverage_patterns(TRIPLE_SIZE),
    }


def overlap_payload(masks: tuple[int, ...]) -> dict[str, object]:
    values = overlap_values(masks)
    return {
        "avg": round(mean(values), 4),
        "variance": round(overlap_variance(masks), 4),
        "exact": dict(sorted(Counter(values).items())),
    }


def current_payload(cases: list[s145.PeriodCase]) -> dict[str, object]:
    current = current_case(cases[-1])
    hit_weights = empirical_hit_weights(cases)
    patterns = fit_nibble_portfolio(hit_weights, seed=RANDOM_SEED)
    pool = low_intersection_pool(current)
    masks = patterns_to_masks(patterns)
    return {
        "target": current.period,
        "latest_settled": current.previous_period,
        "pool12": list(pool),
        "hit_weights": [round(value, 6) for value in hit_weights],
        "patterns": patterns_to_lists(patterns),
        "overlap": overlap_payload(masks),
        "scenario_score": round(portfolio_score(masks, hit_weights), 6),
        "tickets": [list(ticket) for ticket in tickets_from_patterns(pool, patterns)],
        "manual_tickets": [list(ticket) for ticket in tickets_from_patterns(pool, manual_spread_patterns())],
    }


def current_case(last_case: s145.PeriodCase) -> s145.PeriodCase:
    current = json.loads((STAGE145_DIR / "random_space_lab.json").read_text(encoding="utf-8"))["current"]
    return s145.PeriodCase(
        period=str(current["target"]["period"]),
        previous_period=str(current["latest_settled"]),
        actual=frozenset(),
        previous=last_case.actual,
        prev_previous=last_case.previous,
        fusion_pick5=tuple(current["selectors"]["fusion_pick5"]),
        fusion_pool12=tuple(current["fusion_pool12"]),
        residual_pick5=tuple(current["selectors"]["residual_pick5"]),
        residual_pool12=tuple(current["residual_pool12"]),
    )


def patterns_to_lists(patterns: Sequence[tuple[int, ...]]) -> list[list[int]]:
    return [[index + 1 for index in pattern] for pattern in patterns]


def build_summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage151 - Overlap Nibble SimOpt", ""]
    lines.extend(walk_lines(payload["walk_forward"]))
    lines.extend(static_lines(payload["static_designs"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines) + "\n"


def walk_lines(walk: Mapping[str, object]) -> list[str]:
    lines = ["## Walk-forward", "", "| design | avg max | lift | ge4 | ge5 | exact |", "|---|---:|---:|---:|---:|---|"]
    for name, row in walk.items():
        lines.append(
            f"| {name} | {row['avg_max_hits']:.3f} | {row['avg_lift_vs_random']:.3f} | "
            f"{row['ge4']} | {row['ge5']} | `{row['exact']}` |"
        )
    lines.append("")
    return lines


def static_lines(designs: Mapping[str, object]) -> list[str]:
    lines = ["## Static Scenario Geometry", "", "| design | score | overlap avg | overlap var | overlap exact |", "|---|---:|---:|---:|---|"]
    for name, row in designs.items():
        overlap = row["overlap"]
        lines.append(
            f"| {name} | {row['scenario_score']:.4f} | {overlap['avg']:.3f} | "
            f"{overlap['variance']:.3f} | `{overlap['exact']}` |"
        )
    lines.append("")
    return lines


def current_lines(current: Mapping[str, object]) -> list[str]:
    lines = [
        "## Current",
        "",
        f"- target: `{current['target']}`",
        f"- pool12: `{format_numbers(current['pool12'])}`",
        f"- patterns: `{current['patterns']}`",
        f"- overlap: `{current['overlap']}`",
        f"- scenario_score: `{current['scenario_score']}`",
        "",
        "### Nibble Tickets",
        "",
    ]
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in current["tickets"])
    lines.extend(["", "### Manual Tickets Reference", ""])
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in current["manual_tickets"])
    lines.append("")
    return lines


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
