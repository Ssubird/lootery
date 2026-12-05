"""Stage153: cross-entropy robust portfolio search for 6-ticket layouts."""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from types import ModuleType
from typing import Mapping, Sequence

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
STAGE151_PATH = ROOT / "experiments" / "stage151_overlap_nibble_simopt" / "run.py"
DIR = Path(__file__).resolve().parent
RESULT_PATH = DIR / "ce_robust_portfolio_search.json"
SUMMARY_PATH = DIR / "summary.md"

TICKET_BUDGET = 6
PAIR_SIZE = 2
TRIPLE_SIZE = 3
MIN_TRAIN_PERIODS = 8
NEIGHBOR_COUNT = 5
CE_ITERATIONS = 3
CE_SAMPLES = 52
ELITE_COUNT = 12
ANNEAL_STEPS = 60
SCENARIO_SAMPLES = 180
TOP_INIT_BOOST = 5.0
PROB_SMOOTHING = 0.68
MIN_PROBABILITY = 0.00015
RANDOM_SEED = 2026153
TRAIN_WEIGHT = 0.32
NEIGHBOR_WEIGHT = 0.28
SCENARIO_WEIGHT = 0.23
ROBUST_WEIGHT = 0.13
COVERAGE_WEIGHT = 0.06
OVERLAP_WEIGHT = 0.035
AVG_WEIGHT = 1.00
GE3_WEIGHT = 0.08
GE4_WEIGHT = 0.42
GE5_WEIGHT = 0.70
GE3 = 3
GE4 = 4
GE5 = 5
FEATURE_SPECS = (
    ("union_size", 5.0, 1.00),
    ("intersection_size", 4.0, 1.15),
    ("union_prev_overlap", 5.0, 1.00),
    ("fusion_prev_overlap", 4.0, 0.70),
    ("residual_prev_overlap", 4.0, 0.80),
    ("prev_repeat", 4.0, 0.65),
    ("line_jaccard", 0.30, 1.10),
)


@dataclass(frozen=True)
class SearchContext:
    stage151: ModuleType
    train: list[object]
    target: object
    outcomes: tuple[int, ...]
    neighbors: list[object]
    hit_weights: tuple[float, ...]


@dataclass(frozen=True)
class EvalRow:
    period: str
    design: str
    max_hits: int
    avg_hits: float
    score: float
    overlap_variance: float
    tickets: tuple[tuple[int, ...], ...]


def main() -> None:
    stage151 = load_stage151()
    cases = stage151.s145.load_cases(stage151.s145.load_draws())
    if len(cases) <= MIN_TRAIN_PERIODS:
        raise ValueError(f"need more than {MIN_TRAIN_PERIODS} cases, got {len(cases)}")
    payload = {
        "stage": "stage153_ce_robust_portfolio_search",
        "scope": "low_intersection_pool12_ticket6",
        "methods": ["cross_entropy_method", "simulated_annealing", "robust_scenario_floor"],
        "periods": [case.period for case in cases],
        "walk_forward": walk_forward(stage151, cases),
        "current": current_payload(stage151, cases),
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def load_stage151() -> ModuleType:
    spec = importlib.util.spec_from_file_location("stage151_overlap_nibble_simopt", STAGE151_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {STAGE151_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.NIBBLE_TRIALS = 10
    module.TOP_CHOICE_COUNT = 12
    module.SIM_OUTCOME_COUNT = 220
    return module


def walk_forward(stage151: ModuleType, cases: list[object]) -> dict[str, object]:
    rows = []
    baseline_rows: dict[str, list[EvalRow]] = {name: [] for name in baseline_names()}
    for index in range(MIN_TRAIN_PERIODS, len(cases)):
        train = cases[:index]
        test = cases[index]
        context = make_context(stage151, train, test, seed=RANDOM_SEED + index)
        searched = search_portfolio(context, seed=RANDOM_SEED + index)
        rows.append(evaluate_actual(context, test, "ce_annealed", masks=searched))
        for name, masks in baseline_masks(stage151, context.hit_weights, seed=RANDOM_SEED + index).items():
            baseline_rows[name].append(evaluate_actual(context, test, name, masks=masks))
    return {
        "selected": summarize_rows(rows),
        "baselines": {name: summarize_rows(base_rows) for name, base_rows in baseline_rows.items()},
        "rows": [row_to_dict(row) for row in rows],
    }


def make_context(stage151: ModuleType, train: list[object], target: object, *, seed: int) -> SearchContext:
    hit_weights = stage151.empirical_hit_weights(train)
    rng = random.Random(seed)
    return SearchContext(
        stage151=stage151,
        train=train,
        target=target,
        outcomes=sample_outcomes(stage151, hit_weights, rng),
        neighbors=nearest_cases(stage151, train, target, count=NEIGHBOR_COUNT),
        hit_weights=hit_weights,
    )


def sample_outcomes(stage151: ModuleType, hit_weights: tuple[float, ...], rng: random.Random) -> tuple[int, ...]:
    rows = []
    for _ in range(SCENARIO_SAMPLES):
        hit_count = weighted_hit_count(hit_weights, rng.random())
        rows.append(rng.choice(stage151.OUTCOME_MASKS_BY_HIT[hit_count]))
    return tuple(rows)


def weighted_hit_count(hit_weights: tuple[float, ...], draw: float) -> int:
    cumulative = 0.0
    for hit_count, weight in enumerate(hit_weights):
        cumulative += weight
        if draw <= cumulative:
            return hit_count
    return len(hit_weights) - 1


def search_portfolio(context: SearchContext, *, seed: int) -> tuple[int, ...]:
    rng = random.Random(seed)
    base = baseline_masks(context.stage151, context.hit_weights, seed=seed)
    probabilities = initial_probabilities(context.stage151, base.values())
    best = max(base.values(), key=lambda masks: portfolio_score(context, masks))
    for _ in range(CE_ITERATIONS):
        sampled = [sample_portfolio(context.stage151, probabilities, rng) for _ in range(CE_SAMPLES)]
        scored = sorted(((portfolio_score(context, masks), masks) for masks in sampled), reverse=True)
        if scored[0][0] > portfolio_score(context, best):
            best = scored[0][1]
        probabilities = update_probabilities(context.stage151, probabilities, [masks for _score, masks in scored[:ELITE_COUNT]])
    return anneal_portfolio(context, best, rng)


def baseline_names() -> tuple[str, ...]:
    return ("manual", "pair", "triple", "quad", "nibble")


def baseline_masks(stage151: ModuleType, hit_weights: tuple[float, ...], *, seed: int) -> dict[str, tuple[int, ...]]:
    return {
        "manual": stage151.patterns_to_masks(stage151.manual_spread_patterns()),
        "pair": stage151.patterns_to_masks(stage151.coverage_patterns(PAIR_SIZE)),
        "triple": stage151.patterns_to_masks(stage151.coverage_patterns(TRIPLE_SIZE)),
        "quad": stage151.patterns_to_masks(stage151.coverage_patterns(4)),
        "nibble": stage151.patterns_to_masks(stage151.fit_nibble_portfolio(hit_weights, seed=seed)),
    }


def initial_probabilities(stage151: ModuleType, base_portfolios: Sequence[tuple[int, ...]]) -> list[float]:
    weights = [1.0] * len(stage151.ALL_TICKET_MASKS)
    index_by_mask = {mask: index for index, mask in enumerate(stage151.ALL_TICKET_MASKS)}
    for portfolio in base_portfolios:
        for mask in portfolio:
            weights[index_by_mask[mask]] += TOP_INIT_BOOST
    return normalize(weights)


def sample_portfolio(stage151: ModuleType, probabilities: list[float], rng: random.Random) -> tuple[int, ...]:
    available = list(range(len(stage151.ALL_TICKET_MASKS)))
    weights = probabilities[:]
    selected = []
    for _ in range(TICKET_BUDGET):
        chosen_pos = weighted_index([weights[index] for index in available], rng.random())
        chosen_index = available.pop(chosen_pos)
        selected.append(stage151.ALL_TICKET_MASKS[chosen_index])
    return tuple(sorted(selected))


def weighted_index(weights: list[float], draw: float) -> int:
    total = sum(weights)
    threshold = draw * total
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if cumulative >= threshold:
            return index
    return len(weights) - 1


def update_probabilities(
    stage151: ModuleType,
    old: list[float],
    elite: list[tuple[int, ...]],
) -> list[float]:
    counts = [MIN_PROBABILITY] * len(stage151.ALL_TICKET_MASKS)
    index_by_mask = {mask: index for index, mask in enumerate(stage151.ALL_TICKET_MASKS)}
    for portfolio in elite:
        for mask in portfolio:
            counts[index_by_mask[mask]] += 1.0
    learned = normalize(counts)
    return normalize([old_value * PROB_SMOOTHING + new_value * (1 - PROB_SMOOTHING) for old_value, new_value in zip(old, learned)])


def normalize(values: Sequence[float]) -> list[float]:
    total = sum(values)
    return [value / total for value in values]


def anneal_portfolio(context: SearchContext, start: tuple[int, ...], rng: random.Random) -> tuple[int, ...]:
    current = start
    current_score = portfolio_score(context, current)
    best = current
    best_score = current_score
    for step in range(ANNEAL_STEPS):
        proposal = replace_one_mask(context.stage151, current, rng)
        proposal_score = portfolio_score(context, proposal)
        temperature = 1.0 - step / ANNEAL_STEPS
        if accept_move(current_score, proposal_score, temperature, rng=rng):
            current, current_score = proposal, proposal_score
        if current_score > best_score:
            best, best_score = current, current_score
    return best


def replace_one_mask(stage151: ModuleType, current: tuple[int, ...], rng: random.Random) -> tuple[int, ...]:
    current_set = set(current)
    replacement = rng.choice(stage151.ALL_TICKET_MASKS)
    while replacement in current_set:
        replacement = rng.choice(stage151.ALL_TICKET_MASKS)
    rows = list(current)
    rows[rng.randrange(len(rows))] = replacement
    return tuple(sorted(rows))


def accept_move(old_score: float, new_score: float, temperature: float, *, rng: random.Random) -> bool:
    if new_score >= old_score:
        return True
    scaled = max(temperature, 0.05)
    return rng.random() < math.exp((new_score - old_score) / scaled)


def portfolio_score(context: SearchContext, masks: tuple[int, ...]) -> float:
    train_score = actual_score(context.stage151, context.train, masks)
    neighbor_score = actual_score(context.stage151, context.neighbors, masks)
    scenario = sampled_scenario_score(masks, context.outcomes)
    robust = robust_floor(context.stage151, masks, context.hit_weights)
    coverage = triple_coverage_ratio(context.stage151, masks)
    overlap = context.stage151.overlap_variance(masks)
    return (
        train_score * TRAIN_WEIGHT
        + neighbor_score * NEIGHBOR_WEIGHT
        + scenario * SCENARIO_WEIGHT
        + robust * ROBUST_WEIGHT
        + coverage * COVERAGE_WEIGHT
        - overlap * OVERLAP_WEIGHT
    )


def actual_score(stage151: ModuleType, cases: list[object], masks: tuple[int, ...]) -> float:
    if not cases:
        return 0.0
    values = [actual_max_hits(stage151, case, masks) for case in cases]
    return (
        mean(values) * AVG_WEIGHT
        + mean(value >= GE3 for value in values) * GE3_WEIGHT
        + mean(value >= GE4 for value in values) * GE4_WEIGHT
        + mean(value >= GE5 for value in values) * GE5_WEIGHT
    )


def actual_max_hits(stage151: ModuleType, case: object, masks: tuple[int, ...]) -> int:
    pool = stage151.low_intersection_pool(case)
    actual = stage151.hit_mask(case, pool)
    return max((mask & actual).bit_count() for mask in masks)


def sampled_scenario_score(masks: tuple[int, ...], outcomes: tuple[int, ...]) -> float:
    values = [max((mask & outcome).bit_count() for mask in masks) for outcome in outcomes]
    return (
        mean(values)
        + mean(value >= GE3 for value in values) * GE3_WEIGHT
        + mean(value >= GE4 for value in values) * GE4_WEIGHT
        + mean(value >= GE5 for value in values) * GE5_WEIGHT
    )


def robust_floor(stage151: ModuleType, masks: tuple[int, ...], hit_weights: tuple[float, ...]) -> float:
    likely = [hit_count for hit_count, weight in enumerate(hit_weights) if weight >= 0.04]
    scores = [stage151.scenario_score(masks, hit_count) for hit_count in likely]
    return min(scores) if scores else 0.0


def triple_coverage_ratio(stage151: ModuleType, masks: tuple[int, ...]) -> float:
    covered = set()
    for mask in masks:
        covered.update(stage151.bit_subsets(mask, TRIPLE_SIZE))
    return len(covered) / len(tuple(itertools.combinations(range(stage151.POOL_SIZE), TRIPLE_SIZE)))


def nearest_cases(stage151: ModuleType, cases: list[object], target: object, *, count: int) -> list[object]:
    target_features = case_features(stage151, target)
    ranked = sorted(cases, key=lambda case: feature_distance(case_features(stage151, case), target_features))
    return ranked[:count]


def case_features(stage151: ModuleType, case: object) -> dict[str, float]:
    base = stage151.s145.regime_features(case)
    union = set(stage151.union_numbers(case))
    base["low_in_union"] = float(sum(number <= 40 for number in union))
    return base


def feature_distance(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    total = 0.0
    for feature, scale, weight in FEATURE_SPECS:
        total += weight * abs(left[feature] - right[feature]) / scale
    return total


def evaluate_actual(context: SearchContext, case: object, design: str, *, masks: tuple[int, ...]) -> EvalRow:
    pool = context.stage151.low_intersection_pool(case)
    actual = context.stage151.hit_mask(case, pool)
    hits = [(mask & actual).bit_count() for mask in masks]
    return EvalRow(
        period=case.period,
        design=design,
        max_hits=max(hits),
        avg_hits=mean(hits),
        score=portfolio_score(context, masks),
        overlap_variance=context.stage151.overlap_variance(masks),
        tickets=context.stage151.tickets_from_patterns(pool, context.stage151.masks_to_patterns(masks)),
    )


def summarize_rows(rows: list[EvalRow]) -> dict[str, object]:
    max_hits = [row.max_hits for row in rows]
    return {
        "n": len(rows),
        "avg_max_hits": round(mean(max_hits), 4),
        "avg_ticket_hits": round(mean(row.avg_hits for row in rows), 4),
        "avg_score": round(mean(row.score for row in rows), 4),
        "avg_overlap_variance": round(mean(row.overlap_variance for row in rows), 4),
        "ge3": sum(hit >= GE3 for hit in max_hits),
        "ge4": sum(hit >= GE4 for hit in max_hits),
        "ge5": sum(hit >= GE5 for hit in max_hits),
        "exact": dict(sorted(Counter(max_hits).items())),
    }


def current_payload(stage151: ModuleType, cases: list[object]) -> dict[str, object]:
    current = stage151.current_case(cases[-1])
    context = make_context(stage151, cases, current, seed=RANDOM_SEED)
    masks = search_portfolio(context, seed=RANDOM_SEED)
    pool = stage151.low_intersection_pool(current)
    return {
        "target": current.period,
        "latest_settled": current.previous_period,
        "pool12": list(pool),
        "score": round(portfolio_score(context, masks), 6),
        "overlap": stage151.overlap_payload(masks),
        "patterns": stage151.patterns_to_lists(stage151.masks_to_patterns(masks)),
        "tickets": [list(ticket) for ticket in stage151.tickets_from_patterns(pool, stage151.masks_to_patterns(masks))],
        "baseline_scores": current_baseline_scores(context),
    }


def current_baseline_scores(context: SearchContext) -> list[dict[str, object]]:
    rows = []
    for name, masks in baseline_masks(context.stage151, context.hit_weights, seed=RANDOM_SEED).items():
        rows.append({
            "name": name,
            "score": round(portfolio_score(context, masks), 6),
            "overlap": context.stage151.overlap_payload(masks),
        })
    return sorted(rows, key=lambda row: row["score"], reverse=True)


def row_to_dict(row: EvalRow) -> dict[str, object]:
    return {
        "period": row.period,
        "design": row.design,
        "max_hits": row.max_hits,
        "avg_hits": round(row.avg_hits, 4),
        "score": round(row.score, 6),
        "overlap_variance": round(row.overlap_variance, 6),
        "tickets": [list(ticket) for ticket in row.tickets],
    }


def build_summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage153 - CE Robust Portfolio Search", ""]
    lines.extend(walk_lines(payload["walk_forward"]))
    lines.extend(baseline_lines(payload["walk_forward"]["baselines"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines) + "\n"


def walk_lines(walk: Mapping[str, object]) -> list[str]:
    summary = walk["selected"]
    return [
        "## Walk-forward CE Search",
        "",
        f"- avg_max_hits: `{summary['avg_max_hits']}`",
        f"- avg_ticket_hits: `{summary['avg_ticket_hits']}`",
        f"- avg_score: `{summary['avg_score']}`",
        f"- ge4/ge5: `{summary['ge4']}/{summary['ge5']}`",
        f"- exact: `{summary['exact']}`",
        "",
    ]


def baseline_lines(baselines: Mapping[str, object]) -> list[str]:
    lines = ["## Baselines", "", "| design | avg max | ge4 | ge5 | score | overlap var |", "|---|---:|---:|---:|---:|---:|"]
    for name, row in baselines.items():
        lines.append(
            f"| {name} | {row['avg_max_hits']:.3f} | {row['ge4']} | {row['ge5']} | "
            f"{row['avg_score']:.3f} | {row['avg_overlap_variance']:.3f} |"
        )
    lines.append("")
    return lines


def current_lines(current: Mapping[str, object]) -> list[str]:
    lines = [
        "## Current",
        "",
        f"- target: `{current['target']}`",
        f"- pool12: `{format_numbers(current['pool12'])}`",
        f"- score: `{current['score']}`",
        f"- overlap: `{current['overlap']}`",
        f"- patterns: `{current['patterns']}`",
        "",
        "### Baseline Scores",
        "",
    ]
    lines.extend(f"- `{row['name']}` score `{row['score']}` overlap `{row['overlap']}`" for row in current["baseline_scores"])
    lines.extend(["", "### Tickets", ""])
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in current["tickets"])
    lines.append("")
    return lines


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
