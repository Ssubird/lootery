"""Stage147: temporal stress test for fusion/residual rule selection."""

from __future__ import annotations

import itertools
import json
import math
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
sys.path.insert(0, str(STAGE145_DIR))

import run as s145  # noqa: E402
from rule_selectors import POOL_SIZE, SelectorSpec, low_cutoff, selector_zoo, source_rank_score, union_numbers

DIR = Path(__file__).resolve().parent
RESULT_PATH = DIR / "temporal_rule_stress.json"
SUMMARY_PATH = DIR / "summary.md"

TICKET_SIZE = 6
TICKET_BUDGET = 6
PAIR_SIZE = 2
MIN_TRAIN_PERIODS = 8
MIN_STUMP_LEAF = 3
GE3 = 3
GE4 = 4
GE5 = 5
GE4_WEIGHT = 0.18
GE5_WEIGHT = 0.32
RANDOM_SEED = 2026147
PERMUTATIONS = 2000
HALF_SPLIT = 2
FEATURE_THRESHOLDS = {
    "union_size": (21.0, 22.0, 23.0),
    "intersection_size": (4.0, 5.0, 6.0),
    "union_prev_overlap": (5.0, 6.0, 7.0, 8.0),
    "residual_prev_overlap": (5.0, 6.0),
    "fusion_prev_overlap": (3.0, 4.0),
    "prev_repeat": (5.0, 6.0, 7.0),
    "line_jaccard": (0.25, 0.30, 0.35),
    "low_in_union": (8.0, 9.0, 10.0, 11.0),
    "prev_low_count": (9.0, 10.0, 11.0),
}


@dataclass(frozen=True)
class StumpSpec:
    feature: str
    threshold: float
    true_selector: str
    false_selector: str


SelectorOutput = dict[str, dict[str, tuple[int, ...]]]


@dataclass(frozen=True)
class ExperimentContext:
    cases: list[s145.PeriodCase]
    selectors: list[SelectorSpec]
    outputs: SelectorOutput


@dataclass(frozen=True)
class ThresholdScan:
    feature: str
    threshold: float
    best: tuple[float, StumpSpec] | None


def main() -> None:
    cases = s145.load_cases(s145.load_draws())
    if len(cases) <= MIN_TRAIN_PERIODS:
        raise ValueError(f"need more than {MIN_TRAIN_PERIODS} cases, got {len(cases)}")
    selectors = selector_zoo()
    context = ExperimentContext(cases, selectors, build_outputs(cases, selectors))
    selector_rows = evaluate_selectors(context)
    selector_summary = summarize_selectors(cases, selector_rows)
    payload = build_payload(context, selector_summary)
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def build_payload(
    context: ExperimentContext,
    selector_summary: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "stage": "stage147_temporal_rule_stress",
        "scope": "fusion_and_residual_only",
        "periods": [case.period for case in context.cases],
        "selector_summary": selector_summary,
        "selector_max_correction": selector_permutation_correction(context, selector_summary),
        "walk_forward_selector": walk_forward_selectors(context),
        "walk_forward_stump": walk_forward_stumps(context),
        "selector_oracle": selector_oracle(context),
        "block_stability": block_stability(context),
        "current": current_decision(context.cases, context.selectors, selector_summary),
    }


def build_outputs(cases: list[s145.PeriodCase], selectors: list[SelectorSpec]) -> SelectorOutput:
    return {
        case.period: {selector.name: selector.choose(case) for selector in selectors}
        for case in cases
    }


def evaluate_selectors(context: ExperimentContext) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case in context.cases:
        for selector in context.selectors:
            numbers = context.outputs[case.period][selector.name]
            rows.append(prediction_row(case, selector.name, numbers, actual=case.actual))
    return rows


def prediction_row(
    case: s145.PeriodCase,
    selector_name: str,
    numbers: tuple[int, ...],
    *,
    actual: frozenset[int],
) -> dict[str, object]:
    hits = len(set(numbers) & actual)
    union_hit_count = len(set(union_numbers(case)) & actual)
    expected = POOL_SIZE * union_hit_count / len(union_numbers(case))
    return {
        "period": case.period,
        "selector": selector_name,
        "numbers": list(numbers),
        "hits": hits,
        "union_hits": union_hit_count,
        "expected_union_random": round(expected, 6),
        "excess_vs_union_random": round(hits - expected, 6),
    }


def summarize_selectors(
    cases: list[s145.PeriodCase],
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    summaries = []
    for selector in sorted({str(row["selector"]) for row in rows}):
        subset = [row for row in rows if row["selector"] == selector]
        summary = summarize_rows(subset)
        summary["selector"] = selector
        summary["conditional_total_hit_p"] = round(conditional_total_hit_p(cases, int(summary["total_hits"])), 6)
        summary["objective"] = round(objective(subset), 6)
        summaries.append(summary)
    summaries.sort(key=lambda row: (-float(row["objective"]), -float(row["avg_hits"]), row["selector"]))
    return summaries


def summarize_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    hits = [int(row["hits"]) for row in rows]
    excess = [float(row["excess_vs_union_random"]) for row in rows]
    return {
        "n": len(rows),
        "avg_hits": round(mean(hits), 4),
        "total_hits": sum(hits),
        "avg_excess_vs_union_random": round(mean(excess), 4),
        "ge3": sum(hit >= GE3 for hit in hits),
        "ge4": sum(hit >= GE4 for hit in hits),
        "ge5": sum(hit >= GE5 for hit in hits),
        "exact": dict(sorted(Counter(hits).items())),
    }


def objective(rows: list[dict[str, object]]) -> float:
    excess = mean(float(row["excess_vs_union_random"]) for row in rows)
    ge4_rate = mean(int(row["hits"]) >= GE4 for row in rows)
    ge5_rate = mean(int(row["hits"]) >= GE5 for row in rows)
    return excess + ge4_rate * GE4_WEIGHT + ge5_rate * GE5_WEIGHT


def conditional_total_hit_p(cases: list[s145.PeriodCase], threshold: int) -> float:
    distribution = [1.0]
    for case in cases:
        distribution = convolve(distribution, random_subset_hit_distribution(case))
    return sum(distribution[threshold:])


def random_subset_hit_distribution(case: s145.PeriodCase) -> list[float]:
    union_size = len(union_numbers(case))
    union_hits = s145.union_hits(case)
    upper = min(POOL_SIZE, union_hits)
    lower = max(0, POOL_SIZE - (union_size - union_hits))
    dist = [0.0] * (POOL_SIZE + 1)
    denom = math.comb(union_size, POOL_SIZE)
    for hits in range(lower, upper + 1):
        dist[hits] = math.comb(union_hits, hits) * math.comb(union_size - union_hits, POOL_SIZE - hits) / denom
    return dist


def convolve(left: list[float], right: list[float]) -> list[float]:
    output = [0.0] * (len(left) + len(right) - 1)
    for left_index, left_value in enumerate(left):
        for right_index, right_value in enumerate(right):
            output[left_index + right_index] += left_value * right_value
    return output


def selector_permutation_correction(
    context: ExperimentContext,
    selector_summary: list[dict[str, object]],
) -> dict[str, object]:
    observed = selector_summary[0]
    actuals = [case.actual for case in context.cases]
    rng = random.Random(RANDOM_SEED)
    null_best = []
    for _ in range(PERMUTATIONS):
        shuffled = actuals[:]
        rng.shuffle(shuffled)
        null_best.append(best_selector_score_under_actuals(context, shuffled))
    return {
        "permutations": PERMUTATIONS,
        "observed_best": observed,
        "max_objective_p": round(mean(score >= float(observed["objective"]) for score in null_best), 6),
        "null_quantiles": quantiles(null_best),
    }


def best_selector_score_under_actuals(
    context: ExperimentContext,
    actuals: Sequence[frozenset[int]],
) -> float:
    best = -999.0
    for selector in context.selectors:
        rows = [
            prediction_row(case, selector.name, context.outputs[case.period][selector.name], actual=actual)
            for case, actual in zip(context.cases, actuals)
        ]
        best = max(best, objective(rows))
    return best


def quantiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        name: round(ordered[min(int(q * (len(ordered) - 1)), len(ordered) - 1)], 6)
        for name, q in {"p50": 0.5, "p90": 0.9, "p95": 0.95, "p99": 0.99}.items()
    }


def walk_forward_selectors(context: ExperimentContext) -> dict[str, object]:
    rows = []
    for index in range(MIN_TRAIN_PERIODS, len(context.cases)):
        train = context.cases[:index]
        test = context.cases[index]
        winner = fit_best_selector(train, context)
        rows.append(prediction_row(test, winner.name, context.outputs[test.period][winner.name], actual=test.actual))
    return {"summary": summarize_rows(rows), "winner_frequency": dict(Counter(row["selector"] for row in rows)), "rows": rows}


def fit_best_selector(
    cases: list[s145.PeriodCase],
    context: ExperimentContext,
) -> SelectorSpec:
    return max(context.selectors, key=lambda selector: selector_train_score(cases, selector, context.outputs))


def selector_train_score(
    cases: list[s145.PeriodCase],
    selector: SelectorSpec,
    outputs: SelectorOutput,
) -> float:
    rows = [prediction_row(case, selector.name, outputs[case.period][selector.name], actual=case.actual) for case in cases]
    return objective(rows)


def walk_forward_stumps(context: ExperimentContext) -> dict[str, object]:
    rows = []
    stumps = []
    for index in range(MIN_TRAIN_PERIODS, len(context.cases)):
        train = context.cases[:index]
        test = context.cases[index]
        stump = fit_best_stump(train, context)
        selector = stump_selector_for_case(stump, test, context.selectors)
        rows.append(prediction_row(test, selector.name, context.outputs[test.period][selector.name], actual=test.actual))
        stumps.append(stump_name(stump))
    return {"summary": summarize_rows(rows), "stump_frequency": dict(Counter(stumps)), "rows": rows}


def fit_best_stump(
    cases: list[s145.PeriodCase],
    context: ExperimentContext,
) -> StumpSpec:
    best: tuple[float, StumpSpec] | None = None
    for feature, thresholds in FEATURE_THRESHOLDS.items():
        for threshold in thresholds:
            best = scan_stump_threshold(cases, context, ThresholdScan(feature, threshold, best))
    if best is None:
        raise ValueError("no stump passed support checks")
    return best[1]


def scan_stump_threshold(
    cases: list[s145.PeriodCase],
    context: ExperimentContext,
    scan: ThresholdScan,
) -> tuple[float, StumpSpec] | None:
    if not stump_has_support(cases, scan.feature, scan.threshold):
        return scan.best
    best = scan.best
    for true_selector in context.selectors:
        for false_selector in context.selectors:
            stump = StumpSpec(scan.feature, scan.threshold, true_selector.name, false_selector.name)
            score = stump_score(cases, context, stump)
            if best is None or score > best[0]:
                best = (score, stump)
    return best


def stump_has_support(cases: list[s145.PeriodCase], feature: str, threshold: float) -> bool:
    true_count = sum(case_features(case)[feature] >= threshold for case in cases)
    false_count = len(cases) - true_count
    return true_count >= MIN_STUMP_LEAF and false_count >= MIN_STUMP_LEAF


def stump_score(
    cases: list[s145.PeriodCase],
    context: ExperimentContext,
    stump: StumpSpec,
) -> float:
    rows = []
    for case in cases:
        selector = stump_selector_for_case(stump, case, context.selectors)
        rows.append(prediction_row(case, selector.name, context.outputs[case.period][selector.name], actual=case.actual))
    return objective(rows)


def stump_selector_for_case(
    stump: StumpSpec,
    case: s145.PeriodCase,
    selectors: list[SelectorSpec],
) -> SelectorSpec:
    selector_name = stump.true_selector if case_features(case)[stump.feature] >= stump.threshold else stump.false_selector
    return selector_by_name(selectors, selector_name)


def selector_by_name(selectors: list[SelectorSpec], name: str) -> SelectorSpec:
    return next(selector for selector in selectors if selector.name == name)


def case_features(case: s145.PeriodCase) -> dict[str, float]:
    base = s145.regime_features(case)
    union = set(union_numbers(case))
    base["low_in_union"] = float(sum(number <= low_cutoff() for number in union))
    base["prev_low_count"] = float(sum(number <= low_cutoff() for number in case.previous))
    return base


def stump_name(stump: StumpSpec) -> str:
    return f"{stump.feature}>={stump.threshold:g}?{stump.true_selector}:{stump.false_selector}"


def selector_oracle(context: ExperimentContext) -> dict[str, object]:
    rows = []
    winners = []
    for case in context.cases:
        best = max(context.selectors, key=lambda selector: oracle_key(case, selector, context.outputs))
        winners.append(best.name)
        rows.append(prediction_row(case, best.name, context.outputs[case.period][best.name], actual=case.actual))
    return {"summary": summarize_rows(rows), "winner_frequency": dict(Counter(winners)), "rows": rows}


def oracle_key(case: s145.PeriodCase, selector: SelectorSpec, outputs: SelectorOutput) -> tuple[int, float, int]:
    numbers = outputs[case.period][selector.name]
    hits = len(set(numbers) & case.actual)
    return hits, sum(source_rank_score(case, number) for number in numbers), -sum(numbers)


def block_stability(context: ExperimentContext) -> dict[str, object]:
    midpoint = len(context.cases) // HALF_SPLIT
    names = ("low12", "source_rank12", "intersection_first12", "prev_overlap12", "neighbor_prev12")
    return {
        name: {
            "first": selector_block_summary(context.cases[:midpoint], selector_by_name(context.selectors, name), context.outputs),
            "second": selector_block_summary(context.cases[midpoint:], selector_by_name(context.selectors, name), context.outputs),
        }
        for name in names
    }


def selector_block_summary(
    cases: list[s145.PeriodCase],
    selector: SelectorSpec,
    outputs: SelectorOutput,
) -> dict[str, object]:
    rows = [prediction_row(case, selector.name, outputs[case.period][selector.name], actual=case.actual) for case in cases]
    return summarize_rows(rows)


def current_decision(
    cases: list[s145.PeriodCase],
    selectors: list[SelectorSpec],
    selector_summary: list[dict[str, object]],
) -> dict[str, object]:
    stage145_current = json.loads((STAGE145_DIR / "random_space_lab.json").read_text(encoding="utf-8"))["current"]
    current_case = current_case_from_stage145(stage145_current, cases[-1])
    all_train_selector = selector_by_name(selectors, str(selector_summary[0]["selector"]))
    context = ExperimentContext(cases, selectors, build_outputs(cases, selectors))
    all_train_stump = fit_best_stump(cases, context)
    stump_selector = stump_selector_for_case(all_train_stump, current_case, selectors)
    selector_numbers = all_train_selector.choose(current_case)
    stump_numbers = stump_selector.choose(current_case)
    return {
        "target": stage145_current["target"],
        "latest_settled": stage145_current["latest_settled"],
        "best_single_selector": all_train_selector.name,
        "best_stump": stump_name(all_train_stump),
        "stump_current_selector": stump_selector.name,
        "single_pool12": list(selector_numbers),
        "stump_pool12": list(stump_numbers),
        "intersection_pool": sorted(set(selector_numbers) & set(stump_numbers)),
        "single_tickets": [list(ticket) for ticket in pair_cover_tickets(selector_numbers)],
        "stump_tickets": [list(ticket) for ticket in pair_cover_tickets(stump_numbers)],
        "features": case_features(current_case),
    }


def current_case_from_stage145(current: Mapping[str, object], last_case: s145.PeriodCase) -> s145.PeriodCase:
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


def pair_cover_tickets(pool: tuple[int, ...]) -> list[tuple[int, ...]]:
    combos = [tuple(combo) for combo in itertools.combinations(pool, TICKET_SIZE)]
    selected: list[tuple[int, ...]] = []
    covered: set[tuple[int, int]] = set()
    while combos and len(selected) < TICKET_BUDGET:
        best = max(combos, key=lambda combo: (new_pair_count(combo, covered), -sum(combo)))
        selected.append(best)
        covered.update(itertools.combinations(best, PAIR_SIZE))
        combos.remove(best)
    return selected


def new_pair_count(combo: tuple[int, ...], covered: set[tuple[int, int]]) -> int:
    return sum(pair not in covered for pair in itertools.combinations(combo, PAIR_SIZE))


def build_summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage147 - Temporal Rule Stress", ""]
    lines.extend(selector_lines(payload["selector_summary"], payload["selector_max_correction"]))
    lines.extend(walk_lines("Walk-forward Single Selector", payload["walk_forward_selector"]))
    lines.extend(walk_lines("Walk-forward Rule Stump", payload["walk_forward_stump"]))
    lines.extend(oracle_lines(payload["selector_oracle"]))
    lines.extend(stability_lines(payload["block_stability"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines) + "\n"


def selector_lines(summary: Sequence[Mapping[str, object]], correction: Mapping[str, object]) -> list[str]:
    lines = [
        "## Selector Zoo",
        "",
        "| selector | avg | excess | ge4 | ge5 | p(total) | objective |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary[:8]:
        lines.append(
            f"| {row['selector']} | {row['avg_hits']:.3f} | {row['avg_excess_vs_union_random']:.3f} | "
            f"{row['ge4']} | {row['ge5']} | {row['conditional_total_hit_p']:.4f} | {row['objective']:.4f} |"
        )
    lines.extend([
        "",
        f"- max-selector permutation p: `{correction['max_objective_p']}`",
        f"- null objective quantiles: `{correction['null_quantiles']}`",
        "",
    ])
    return lines


def walk_lines(title: str, row: Mapping[str, object]) -> list[str]:
    summary = row["summary"]
    frequency_key = "winner_frequency" if "winner_frequency" in row else "stump_frequency"
    return [
        f"## {title}",
        "",
        f"- avg_hits: `{summary['avg_hits']}`",
        f"- avg_excess_vs_union_random: `{summary['avg_excess_vs_union_random']}`",
        f"- ge4/ge5: `{summary['ge4']}/{summary['ge5']}`",
        f"- choices: `{row[frequency_key]}`",
        "",
    ]


def oracle_lines(row: Mapping[str, object]) -> list[str]:
    summary = row["summary"]
    return [
        "## Retrospective Oracle",
        "",
        f"- avg_hits: `{summary['avg_hits']}`",
        f"- ge4/ge5: `{summary['ge4']}/{summary['ge5']}`",
        f"- winner_frequency: `{row['winner_frequency']}`",
        "",
    ]


def stability_lines(stability: Mapping[str, object]) -> list[str]:
    lines = ["## Block Stability", "", "| selector | first avg | second avg | first ge4 | second ge4 |", "|---|---:|---:|---:|---:|"]
    for selector, row in stability.items():
        first = row["first"]
        second = row["second"]
        lines.append(f"| {selector} | {first['avg_hits']:.3f} | {second['avg_hits']:.3f} | {first['ge4']} | {second['ge4']} |")
    lines.append("")
    return lines


def current_lines(row: Mapping[str, object]) -> list[str]:
    lines = [
        "## Current",
        "",
        f"- target: `{row['target']['period']}`",
        f"- best_single_selector: `{row['best_single_selector']}`",
        f"- best_stump: `{row['best_stump']}`",
        f"- stump_current_selector: `{row['stump_current_selector']}`",
        f"- single_pool12: `{format_numbers(row['single_pool12'])}`",
        f"- stump_pool12: `{format_numbers(row['stump_pool12'])}`",
        f"- intersection_pool: `{format_numbers(row['intersection_pool'])}`",
        "",
        "### Stump Tickets",
        "",
    ]
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in row["stump_tickets"])
    lines.append("")
    return lines


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
