"""Stage152: hybrid simulation optimizer combining all recent ideas."""

from __future__ import annotations

import importlib.util
import itertools
import json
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
RESULT_PATH = DIR / "all_ideas_hybrid_simopt.json"
SUMMARY_PATH = DIR / "summary.md"

TICKET_BUDGET = 6
PAIR_SIZE = 2
TRIPLE_SIZE = 3
QUAD_SIZE = 4
MIN_TRAIN_PERIODS = 8
NEIGHBOR_COUNT = 5
RANDOM_SEED = 2026152
TRAIN_WEIGHT = 0.42
NEIGHBOR_WEIGHT = 0.30
SCENARIO_WEIGHT = 0.24
OVERLAP_WEIGHT = 0.04
AVG_WEIGHT = 1.00
GE3_WEIGHT = 0.10
GE4_WEIGHT = 0.36
GE5_WEIGHT = 0.58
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
class Candidate:
    name: str
    patterns: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class EvalRow:
    period: str
    design: str
    max_hits: int
    avg_hits: float
    scenario_score: float
    overlap_variance: float
    tickets: tuple[tuple[int, ...], ...]


def main() -> None:
    stage151 = load_stage151()
    cases = stage151.s145.load_cases(stage151.s145.load_draws())
    if len(cases) <= MIN_TRAIN_PERIODS:
        raise ValueError(f"need more than {MIN_TRAIN_PERIODS} cases, got {len(cases)}")
    payload = {
        "stage": "stage152_all_ideas_hybrid_simopt",
        "scope": "low_intersection_pool12_ticket6",
        "combined_ideas": [
            "current-state nearest neighbors",
            "low_intersection12 pool",
            "pairwise-overlap balance",
            "manual spread ge4 bias",
            "covering designs",
            "randomized nibble simulation optimization",
            "exact scenario enumeration",
        ],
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
    return module


def walk_forward(stage151: ModuleType, cases: list[object]) -> dict[str, object]:
    rows = []
    choice_counts = Counter()
    candidate_summaries: dict[str, list[EvalRow]] = {}
    for index in range(MIN_TRAIN_PERIODS, len(cases)):
        train = cases[:index]
        test = cases[index]
        candidates = build_candidates(stage151, train, test, seed=RANDOM_SEED + index)
        chosen = choose_candidate(stage151, train, test, candidates=candidates)
        choice_counts[chosen.name] += 1
        rows.append(evaluate_actual(stage151, test, chosen))
        for candidate in candidates:
            candidate_summaries.setdefault(candidate.name, []).append(evaluate_actual(stage151, test, candidate))
    return {
        "selected": summarize_eval_rows(rows),
        "choice_frequency": dict(choice_counts),
        "candidate_summary": {
            name: summarize_eval_rows(candidate_rows)
            for name, candidate_rows in sorted(candidate_summaries.items())
        },
        "rows": [eval_row_to_dict(row) for row in rows],
    }


def build_candidates(
    stage151: ModuleType,
    train: list[object],
    target: object,
    *,
    seed: int,
) -> list[Candidate]:
    weights = stage151.empirical_hit_weights(train)
    base = [
        Candidate("manual_spread", stage151.manual_spread_patterns()),
        Candidate("pair_cover", stage151.coverage_patterns(PAIR_SIZE)),
        Candidate("triple_cover", stage151.coverage_patterns(TRIPLE_SIZE)),
        Candidate("quad_cover", stage151.coverage_patterns(QUAD_SIZE)),
        Candidate("nibble", stage151.fit_nibble_portfolio(weights, seed=seed)),
    ]
    return base + [Candidate("hybrid_blend", hybrid_blend(stage151, train, target, candidates=base))]


def hybrid_blend(
    stage151: ModuleType,
    train: list[object],
    target: object,
    *,
    candidates: list[Candidate],
) -> tuple[tuple[int, ...], ...]:
    pattern_pool = sorted({pattern for candidate in candidates for pattern in candidate.patterns})
    selected: list[tuple[int, ...]] = []
    while len(selected) < TICKET_BUDGET:
        best = max(
            (pattern for pattern in pattern_pool if pattern not in selected),
            key=lambda pattern: hybrid_score(stage151, train, target, patterns=tuple(selected + [pattern])),
        )
        selected.append(best)
    return tuple(selected)


def choose_candidate(
    stage151: ModuleType,
    train: list[object],
    target: object,
    *,
    candidates: list[Candidate],
) -> Candidate:
    return max(candidates, key=lambda candidate: hybrid_score(stage151, train, target, patterns=candidate.patterns))


def hybrid_score(
    stage151: ModuleType,
    train: list[object],
    target: object,
    *,
    patterns: tuple[tuple[int, ...], ...],
) -> float:
    neighbor_cases = nearest_cases(stage151, train, target, count=NEIGHBOR_COUNT)
    train_score = actual_score(stage151, train, patterns)
    neighbor_score = actual_score(stage151, neighbor_cases, patterns)
    masks = stage151.patterns_to_masks(patterns)
    scenario = scenario_score_safe(stage151, masks, stage151.empirical_hit_weights(train))
    overlap = overlap_variance_safe(stage151, masks)
    return (
        train_score * TRAIN_WEIGHT
        + neighbor_score * NEIGHBOR_WEIGHT
        + scenario * SCENARIO_WEIGHT
        - overlap * OVERLAP_WEIGHT
    )


def scenario_score_safe(stage151: ModuleType, masks: tuple[int, ...], weights: tuple[float, ...]) -> float:
    scenario = sum(weights[hits] * stage151.scenario_score(masks, hits) for hits in range(len(weights)))
    return scenario - overlap_variance_safe(stage151, masks) * stage151.OVERLAP_VAR_WEIGHT


def overlap_variance_safe(stage151: ModuleType, masks: tuple[int, ...]) -> float:
    if len(masks) < PAIR_SIZE:
        return 0.0
    return stage151.overlap_variance(masks)


def actual_score(stage151: ModuleType, cases: list[object], patterns: tuple[tuple[int, ...], ...]) -> float:
    if not cases:
        return 0.0
    hits = [actual_max_hits(stage151, case, patterns) for case in cases]
    return (
        mean(hits) * AVG_WEIGHT
        + mean(hit >= GE3 for hit in hits) * GE3_WEIGHT
        + mean(hit >= GE4 for hit in hits) * GE4_WEIGHT
        + mean(hit >= GE5 for hit in hits) * GE5_WEIGHT
    )


def actual_max_hits(stage151: ModuleType, case: object, patterns: tuple[tuple[int, ...], ...]) -> int:
    pool = stage151.low_intersection_pool(case)
    actual = stage151.hit_mask(case, pool)
    masks = stage151.patterns_to_masks(patterns)
    return max((mask & actual).bit_count() for mask in masks)


def nearest_cases(
    stage151: ModuleType,
    cases: list[object],
    target: object,
    *,
    count: int,
) -> list[object]:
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


def evaluate_actual(stage151: ModuleType, case: object, candidate: Candidate) -> EvalRow:
    pool = stage151.low_intersection_pool(case)
    actual = stage151.hit_mask(case, pool)
    masks = stage151.patterns_to_masks(candidate.patterns)
    hits = [(mask & actual).bit_count() for mask in masks]
    weights = stage151.empirical_hit_weights([case])
    return EvalRow(
        period=case.period,
        design=candidate.name,
        max_hits=max(hits),
        avg_hits=mean(hits),
        scenario_score=stage151.portfolio_score(masks, weights),
        overlap_variance=stage151.overlap_variance(masks),
        tickets=stage151.tickets_from_patterns(pool, candidate.patterns),
    )


def summarize_eval_rows(rows: list[EvalRow]) -> dict[str, object]:
    max_hits = [row.max_hits for row in rows]
    return {
        "n": len(rows),
        "avg_max_hits": round(mean(max_hits), 4),
        "avg_ticket_hits": round(mean(row.avg_hits for row in rows), 4),
        "avg_scenario_score": round(mean(row.scenario_score for row in rows), 4),
        "avg_overlap_variance": round(mean(row.overlap_variance for row in rows), 4),
        "ge3": sum(hit >= GE3 for hit in max_hits),
        "ge4": sum(hit >= GE4 for hit in max_hits),
        "ge5": sum(hit >= GE5 for hit in max_hits),
        "exact": dict(sorted(Counter(max_hits).items())),
    }


def current_payload(stage151: ModuleType, cases: list[object]) -> dict[str, object]:
    current = stage151.current_case(cases[-1])
    candidates = build_candidates(stage151, cases, current, seed=RANDOM_SEED)
    chosen = choose_candidate(stage151, cases, current, candidates=candidates)
    return {
        "target": current.period,
        "latest_settled": current.previous_period,
        "pool12": list(stage151.low_intersection_pool(current)),
        "chosen_design": chosen.name,
        "chosen_patterns": stage151.patterns_to_lists(chosen.patterns),
        "neighbor_periods": [case.period for case in nearest_cases(stage151, cases, current, count=NEIGHBOR_COUNT)],
        "candidate_scores": current_candidate_scores(stage151, cases, current, candidates=candidates),
        "tickets": [list(ticket) for ticket in stage151.tickets_from_patterns(stage151.low_intersection_pool(current), chosen.patterns)],
    }


def current_candidate_scores(
    stage151: ModuleType,
    train: list[object],
    current: object,
    *,
    candidates: list[Candidate],
) -> list[dict[str, object]]:
    rows = []
    for candidate in candidates:
        masks = stage151.patterns_to_masks(candidate.patterns)
        rows.append({
            "name": candidate.name,
            "score": round(hybrid_score(stage151, train, current, patterns=candidate.patterns), 6),
            "scenario": round(stage151.portfolio_score(masks, stage151.empirical_hit_weights(train)), 6),
            "overlap": stage151.overlap_payload(masks),
            "patterns": stage151.patterns_to_lists(candidate.patterns),
        })
    return sorted(rows, key=lambda row: row["score"], reverse=True)


def eval_row_to_dict(row: EvalRow) -> dict[str, object]:
    return {
        "period": row.period,
        "design": row.design,
        "max_hits": row.max_hits,
        "avg_hits": round(row.avg_hits, 4),
        "scenario_score": round(row.scenario_score, 6),
        "overlap_variance": round(row.overlap_variance, 6),
        "tickets": [list(ticket) for ticket in row.tickets],
    }


def build_summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage152 - All Ideas Hybrid SimOpt", ""]
    lines.extend(walk_lines(payload["walk_forward"]))
    lines.extend(candidate_lines(payload["walk_forward"]["candidate_summary"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines) + "\n"


def walk_lines(walk: Mapping[str, object]) -> list[str]:
    summary = walk["selected"]
    return [
        "## Walk-forward Selected",
        "",
        f"- avg_max_hits: `{summary['avg_max_hits']}`",
        f"- avg_ticket_hits: `{summary['avg_ticket_hits']}`",
        f"- ge4/ge5: `{summary['ge4']}/{summary['ge5']}`",
        f"- exact: `{summary['exact']}`",
        f"- choice_frequency: `{walk['choice_frequency']}`",
        "",
    ]


def candidate_lines(summary: Mapping[str, object]) -> list[str]:
    lines = ["## Candidate Designs", "", "| design | avg max | ge4 | ge5 | scenario | overlap var |", "|---|---:|---:|---:|---:|---:|"]
    for name, row in summary.items():
        lines.append(
            f"| {name} | {row['avg_max_hits']:.3f} | {row['ge4']} | {row['ge5']} | "
            f"{row['avg_scenario_score']:.3f} | {row['avg_overlap_variance']:.3f} |"
        )
    lines.append("")
    return lines


def current_lines(current: Mapping[str, object]) -> list[str]:
    lines = [
        "## Current",
        "",
        f"- target: `{current['target']}`",
        f"- chosen_design: `{current['chosen_design']}`",
        f"- pool12: `{format_numbers(current['pool12'])}`",
        f"- neighbor_periods: `{' '.join(current['neighbor_periods'])}`",
        f"- chosen_patterns: `{current['chosen_patterns']}`",
        "",
        "### Candidate Scores",
        "",
    ]
    lines.extend(
        f"- `{row['name']}` score `{row['score']}` scenario `{row['scenario']}` overlap `{row['overlap']}`"
        for row in current["candidate_scores"]
    )
    lines.extend(["", "### Tickets", ""])
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in current["tickets"])
    lines.append("")
    return lines


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
