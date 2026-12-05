"""Stage150: learn ticket index patterns on the low-intersection pool."""

from __future__ import annotations

import itertools
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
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
RESULT_PATH = DIR / "low_intersection_ticket_pattern.json"
SUMMARY_PATH = DIR / "summary.md"

TICKET_SIZE = 6
TICKET_BUDGET = 6
PAIR_SIZE = 2
TRIPLE_SIZE = 3
QUAD_SIZE = 4
MIN_TRAIN_PERIODS = 8
RANDOM_SEED = 2026150
RANDOM_PORTFOLIOS = 3000
AVG_WEIGHT = 1.00
GE3_WEIGHT = 0.08
GE4_WEIGHT = 0.22
GE5_WEIGHT = 0.42
GE3 = 3
GE4 = 4
GE5 = 5
INDEXES = tuple(range(POOL_SIZE))
ALL_COMBOS = tuple(itertools.combinations(INDEXES, TICKET_SIZE))


@dataclass(frozen=True)
class EvalRow:
    period: str
    pool: tuple[int, ...]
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
        "stage": "stage150_low_intersection_ticket_pattern",
        "scope": "low_intersection_pool12_ticket6",
        "periods": [case.period for case in cases],
        "deterministic_designs": deterministic_designs_payload(cases),
        "walk_forward_learned": walk_forward_learned(cases),
        "current": current_payload(cases),
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def low_intersection_pool(case: s145.PeriodCase) -> tuple[int, ...]:
    both = set(case.fusion_pool12) & set(case.residual_pool12)
    ordered = sorted(union_numbers(case), key=lambda number: (number not in both, number))
    return tuple(ordered[:POOL_SIZE])


def actual_indexes(case: s145.PeriodCase, pool: tuple[int, ...]) -> frozenset[int]:
    return frozenset(index for index, number in enumerate(pool) if number in case.actual)


def tickets_from_patterns(pool: tuple[int, ...], patterns: Sequence[tuple[int, ...]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(pool[index] for index in pattern) for pattern in patterns)


def evaluate_patterns(
    case: s145.PeriodCase,
    patterns: tuple[tuple[int, ...], ...],
) -> EvalRow:
    pool = low_intersection_pool(case)
    actual = actual_indexes(case, pool)
    hits = [len(set(pattern) & actual) for pattern in patterns]
    return EvalRow(
        period=case.period,
        pool=pool,
        patterns=patterns,
        tickets=tickets_from_patterns(pool, patterns),
        max_hits=max(hits),
        avg_hits=mean(hits),
        random_avg_max_hits=random_baseline(case, pool),
    )


def random_baseline(case: s145.PeriodCase, pool: tuple[int, ...]) -> float:
    rng = random.Random(f"{RANDOM_SEED}:{case.period}:{pool}")
    actual = set(actual_indexes(case, pool))
    values = []
    for _ in range(RANDOM_PORTFOLIOS):
        patterns = rng.sample(ALL_COMBOS, TICKET_BUDGET)
        values.append(max(len(set(pattern) & actual) for pattern in patterns))
    return mean(values)


def pattern_objective(cases: list[s145.PeriodCase], patterns: tuple[tuple[int, ...], ...]) -> float:
    max_hits = [max_hits_for_patterns(case, patterns) for case in cases]
    return (
        mean(max_hits) * AVG_WEIGHT
        + mean(hit >= GE3 for hit in max_hits) * GE3_WEIGHT
        + mean(hit >= GE4 for hit in max_hits) * GE4_WEIGHT
        + mean(hit >= GE5 for hit in max_hits) * GE5_WEIGHT
    )


def max_hits_for_patterns(
    case: s145.PeriodCase,
    patterns: tuple[tuple[int, ...], ...],
) -> int:
    pool = low_intersection_pool(case)
    actual = actual_indexes(case, pool)
    return max(len(set(pattern) & actual) for pattern in patterns)


def fit_learned_patterns(cases: list[s145.PeriodCase]) -> tuple[tuple[int, ...], ...]:
    selected: list[tuple[int, ...]] = []
    remaining = set(ALL_COMBOS)
    while len(selected) < TICKET_BUDGET:
        best = max(remaining, key=lambda combo: learned_candidate_key(cases, selected, combo))
        selected.append(best)
        remaining.remove(best)
    return tuple(selected)


def learned_candidate_key(
    cases: list[s145.PeriodCase],
    selected: list[tuple[int, ...]],
    combo: tuple[int, ...],
) -> tuple[float, int]:
    patterns = tuple(selected + [combo])
    return pattern_objective(cases, patterns), new_subsets_score(patterns, TRIPLE_SIZE)


def new_subsets_score(patterns: Sequence[tuple[int, ...]], subset_size: int) -> int:
    seen = set()
    for pattern in patterns:
        seen.update(itertools.combinations(pattern, subset_size))
    return len(seen)


def coverage_patterns(subset_size: int) -> tuple[tuple[int, ...], ...]:
    selected: list[tuple[int, ...]] = []
    covered: set[tuple[int, ...]] = set()
    remaining = set(ALL_COMBOS)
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


def deterministic_designs_payload(cases: list[s145.PeriodCase]) -> dict[str, object]:
    designs = deterministic_patterns()
    return {name: design_payload(cases[MIN_TRAIN_PERIODS:], patterns) for name, patterns in designs.items()}


def deterministic_patterns() -> dict[str, tuple[tuple[int, ...], ...]]:
    return {
        "pair_cover": coverage_patterns(PAIR_SIZE),
        "triple_cover": coverage_patterns(TRIPLE_SIZE),
        "quad_cover": coverage_patterns(QUAD_SIZE),
        "manual_spread": manual_spread_patterns(),
    }


def manual_spread_patterns() -> tuple[tuple[int, ...], ...]:
    return (
        (0, 1, 2, 3, 4, 5),
        (6, 7, 8, 9, 10, 11),
        (0, 2, 4, 6, 8, 10),
        (1, 3, 5, 7, 9, 11),
        (0, 1, 6, 7, 8, 9),
        (2, 3, 4, 5, 10, 11),
    )


def design_payload(cases: list[s145.PeriodCase], patterns: tuple[tuple[int, ...], ...]) -> dict[str, object]:
    rows = [evaluate_patterns(case, patterns) for case in cases]
    return {"patterns": patterns_to_lists(patterns), "coverage": coverage_stats(patterns), "summary": summarize_eval_rows(rows)}


def coverage_stats(patterns: tuple[tuple[int, ...], ...]) -> dict[str, int]:
    return {
        "pairs": new_subsets_score(patterns, PAIR_SIZE),
        "triples": new_subsets_score(patterns, TRIPLE_SIZE),
        "quads": new_subsets_score(patterns, QUAD_SIZE),
    }


def summarize_eval_rows(rows: list[EvalRow]) -> dict[str, object]:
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


def walk_forward_learned(cases: list[s145.PeriodCase]) -> dict[str, object]:
    rows = []
    pattern_counts = Counter()
    for index in range(MIN_TRAIN_PERIODS, len(cases)):
        train = cases[:index]
        test = cases[index]
        patterns = fit_learned_patterns(train)
        row = evaluate_patterns(test, patterns)
        rows.append(row)
        pattern_counts.update(pattern_label(pattern) for pattern in patterns)
    return {
        "summary": summarize_eval_rows(rows),
        "top_patterns": dict(pattern_counts.most_common(12)),
        "rows": [eval_row_to_dict(row) for row in rows],
    }


def pattern_label(pattern: tuple[int, ...]) -> str:
    return "".join(f"{index + 1:02d}" for index in pattern)


def eval_row_to_dict(row: EvalRow) -> dict[str, object]:
    return {
        "period": row.period,
        "pool": list(row.pool),
        "patterns": patterns_to_lists(row.patterns),
        "tickets": [list(ticket) for ticket in row.tickets],
        "max_hits": row.max_hits,
        "avg_hits": round(row.avg_hits, 4),
        "random_avg_max_hits": round(row.random_avg_max_hits, 4),
        "lift_vs_random": round(row.max_hits - row.random_avg_max_hits, 4),
    }


def patterns_to_lists(patterns: Sequence[tuple[int, ...]]) -> list[list[int]]:
    return [[index + 1 for index in pattern] for pattern in patterns]


def current_payload(cases: list[s145.PeriodCase]) -> dict[str, object]:
    current = current_case(cases[-1])
    learned_patterns = fit_learned_patterns(cases)
    recommended_name, recommended_patterns = choose_recommended_design(cases)
    pool = low_intersection_pool(current)
    learned_tickets = tickets_from_patterns(pool, learned_patterns)
    recommended_tickets = tickets_from_patterns(pool, recommended_patterns)
    return {
        "target": current.period,
        "latest_settled": current.previous_period,
        "pool12": list(pool),
        "learned_patterns": patterns_to_lists(learned_patterns),
        "learned_coverage": coverage_stats(learned_patterns),
        "learned_tickets": [list(ticket) for ticket in learned_tickets],
        "recommended_design": recommended_name,
        "recommended_patterns": patterns_to_lists(recommended_patterns),
        "recommended_coverage": coverage_stats(recommended_patterns),
        "recommended_tickets": [list(ticket) for ticket in recommended_tickets],
    }


def choose_recommended_design(cases: list[s145.PeriodCase]) -> tuple[str, tuple[tuple[int, ...], ...]]:
    evaluated = []
    for name, patterns in deterministic_patterns().items():
        summary = design_payload(cases[MIN_TRAIN_PERIODS:], patterns)["summary"]
        key = (summary["avg_lift_vs_random"], summary["ge4"], summary["avg_max_hits"])
        evaluated.append((key, name, patterns))
    _key, name, patterns = max(evaluated)
    return name, patterns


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


def build_summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage150 - Low Intersection Ticket Pattern", ""]
    lines.extend(deterministic_lines(payload["deterministic_designs"]))
    lines.extend(walk_lines(payload["walk_forward_learned"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines) + "\n"


def deterministic_lines(designs: Mapping[str, object]) -> list[str]:
    lines = ["## Deterministic Designs", "", "| design | avg max | lift | ge4 | ge5 | coverage |", "|---|---:|---:|---:|---:|---|"]
    for name, row in designs.items():
        summary = row["summary"]
        lines.append(
            f"| {name} | {summary['avg_max_hits']:.3f} | {summary['avg_lift_vs_random']:.3f} | "
            f"{summary['ge4']} | {summary['ge5']} | `{row['coverage']}` |"
        )
    lines.append("")
    return lines


def walk_lines(row: Mapping[str, object]) -> list[str]:
    summary = row["summary"]
    return [
        "## Walk-forward Learned Pattern",
        "",
        f"- avg_max_hits: `{summary['avg_max_hits']}`",
        f"- avg_lift_vs_random: `{summary['avg_lift_vs_random']}`",
        f"- ge4/ge5: `{summary['ge4']}/{summary['ge5']}`",
        f"- exact: `{summary['exact']}`",
        f"- top_patterns: `{row['top_patterns']}`",
        "",
    ]


def current_lines(current: Mapping[str, object]) -> list[str]:
    lines = [
        "## Current",
        "",
        f"- target: `{current['target']}`",
        f"- pool12: `{format_numbers(current['pool12'])}`",
        f"- recommended_design: `{current['recommended_design']}`",
        f"- recommended_patterns: `{current['recommended_patterns']}`",
        f"- recommended_coverage: `{current['recommended_coverage']}`",
        "",
        "### Recommended Tickets",
        "",
    ]
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in current["recommended_tickets"])
    lines.append("")
    return lines


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
