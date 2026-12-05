"""Stage148: current-state nearest-neighbor selector probe."""

from __future__ import annotations

import json
import math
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

from rule_selectors import POOL_SIZE, SelectorSpec, low_cutoff, selector_zoo, union_numbers  # noqa: E402

sys.path.remove(str(STAGE147_DIR))
import run as s145  # noqa: E402

DIR = Path(__file__).resolve().parent
RESULT_PATH = DIR / "current_state_neighbor_probe.json"
SUMMARY_PATH = DIR / "summary.md"

MIN_TRAIN_PERIODS = 8
GE3 = 3
GE4 = 4
GE5 = 5
GE4_WEIGHT = 0.18
GE5_WEIGHT = 0.32
MAX_NUMBER = 80
LOW_COUNT = 40
DRAW_SIZE = 20
K_VALUES = (3, 5, 7)
FEATURE_SPECS = (
    ("union_size", 5.0, 1.00),
    ("intersection_size", 4.0, 1.15),
    ("union_prev_overlap", 5.0, 1.00),
    ("fusion_prev_overlap", 4.0, 0.70),
    ("residual_prev_overlap", 4.0, 0.80),
    ("prev_repeat", 4.0, 0.65),
    ("line_jaccard", 0.30, 1.10),
    ("low_in_union", 4.0, 0.80),
    ("prev_low_count", 4.0, 0.55),
)


@dataclass(frozen=True)
class Context:
    cases: list[s145.PeriodCase]
    selectors: list[SelectorSpec]
    outputs: dict[str, dict[str, tuple[int, ...]]]


def main() -> None:
    cases = s145.load_cases(s145.load_draws())
    if len(cases) <= MIN_TRAIN_PERIODS:
        raise ValueError(f"need more than {MIN_TRAIN_PERIODS} cases, got {len(cases)}")
    selectors = selector_zoo()
    context = Context(cases, selectors, build_outputs(cases, selectors))
    current = current_case(cases[-1])
    payload = {
        "stage": "stage148_current_state_neighbor_probe",
        "scope": "fusion_and_residual_only",
        "periods": [case.period for case in cases],
        "low_decomposition": low_decomposition(cases),
        "walk_forward_neighbors": walk_forward_neighbors(context),
        "current_state": current_state_payload(context, current),
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def build_outputs(cases: list[s145.PeriodCase], selectors: list[SelectorSpec]) -> dict[str, dict[str, tuple[int, ...]]]:
    return {
        case.period: {selector.name: selector.choose(case) for selector in selectors}
        for case in cases
    }


def prediction_row(
    case: s145.PeriodCase,
    selector: SelectorSpec,
    numbers: tuple[int, ...],
    *,
    actual: frozenset[int],
) -> dict[str, object]:
    hits = len(set(numbers) & actual)
    union_hit_count = len(set(union_numbers(case)) & actual)
    expected = POOL_SIZE * union_hit_count / len(union_numbers(case))
    return {
        "period": case.period,
        "selector": selector.name,
        "numbers": list(numbers),
        "hits": hits,
        "union_hits": union_hit_count,
        "expected_union_random": round(expected, 6),
        "excess_vs_union_random": round(hits - expected, 6),
    }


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


def walk_forward_neighbors(context: Context) -> dict[str, object]:
    result = {}
    for neighbor_count in K_VALUES:
        rows = []
        choices = []
        neighbor_periods = []
        for index in range(MIN_TRAIN_PERIODS, len(context.cases)):
            train = context.cases[:index]
            test = context.cases[index]
            selector, neighbors = choose_selector_from_neighbors(context, train, test, neighbor_count=neighbor_count)
            numbers = context.outputs[test.period][selector.name]
            rows.append(prediction_row(test, selector, numbers, actual=test.actual))
            choices.append(selector.name)
            neighbor_periods.append([case.period for case in neighbors])
        result[f"k{neighbor_count}"] = {
            "summary": summarize_rows(rows),
            "choice_frequency": dict(Counter(choices)),
            "neighbor_periods": neighbor_periods,
            "rows": rows,
        }
    return result


def choose_selector_from_neighbors(
    context: Context,
    train: list[s145.PeriodCase],
    target: s145.PeriodCase,
    *,
    neighbor_count: int,
) -> tuple[SelectorSpec, list[s145.PeriodCase]]:
    neighbors = nearest_cases(train, target, neighbor_count)
    best = max(context.selectors, key=lambda selector: selector_score(context, neighbors, selector))
    return best, neighbors


def selector_score(context: Context, cases: list[s145.PeriodCase], selector: SelectorSpec) -> float:
    rows = [
        prediction_row(case, selector, context.outputs[case.period][selector.name], actual=case.actual)
        for case in cases
    ]
    return objective(rows)


def nearest_cases(
    cases: list[s145.PeriodCase],
    target: s145.PeriodCase,
    neighbor_count: int,
) -> list[s145.PeriodCase]:
    target_features = case_features(target)
    ranked = sorted(cases, key=lambda case: feature_distance(case_features(case), target_features))
    return ranked[:neighbor_count]


def feature_distance(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    total = 0.0
    for feature, scale, weight in FEATURE_SPECS:
        total += weight * abs(left[feature] - right[feature]) / scale
    return total


def case_features(case: s145.PeriodCase) -> dict[str, float]:
    base = s145.regime_features(case)
    union = set(union_numbers(case))
    base["low_in_union"] = float(sum(number <= low_cutoff() for number in union))
    base["prev_low_count"] = float(sum(number <= low_cutoff() for number in case.previous))
    return base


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


def current_state_payload(context: Context, current: s145.PeriodCase) -> dict[str, object]:
    rows = {}
    for neighbor_count in K_VALUES:
        selector, neighbors = choose_selector_from_neighbors(context, context.cases, current, neighbor_count=neighbor_count)
        rows[f"k{neighbor_count}"] = current_neighbor_row(context, current, selector, neighbors=neighbors)
    return {
        "target": current.period,
        "latest_settled": current.previous_period,
        "features": case_features(current),
        "by_k": rows,
    }


def current_neighbor_row(
    context: Context,
    current: s145.PeriodCase,
    selector: SelectorSpec,
    *,
    neighbors: list[s145.PeriodCase],
) -> dict[str, object]:
    neighbor_rows = [
        prediction_row(case, selector, context.outputs[case.period][selector.name], actual=case.actual)
        for case in neighbors
    ]
    current_numbers = selector.choose(current)
    return {
        "selector": selector.name,
        "pool12": list(current_numbers),
        "neighbor_periods": [case.period for case in neighbors],
        "neighbor_summary": summarize_rows(neighbor_rows),
        "neighbor_details": neighbor_rows,
    }


def low_decomposition(cases: list[s145.PeriodCase]) -> dict[str, object]:
    rows = []
    for case in cases:
        union = set(union_numbers(case))
        low_union = {number for number in union if number <= low_cutoff()}
        low12 = set(sorted(union)[:POOL_SIZE])
        rows.append({
            "period": case.period,
            "actual_low": sum(number <= low_cutoff() for number in case.actual),
            "union_low_count": len(low_union),
            "union_low_hits": len(low_union & case.actual),
            "low12_hits": len(low12 & case.actual),
            "union_hits": len(union & case.actual),
        })
    total_actual_low = sum(int(row["actual_low"]) for row in rows)
    return {
        "actual_low_avg": round(mean(int(row["actual_low"]) for row in rows), 4),
        "actual_low_total": total_actual_low,
        "actual_low_tail_p": round(low_count_tail_probability(len(cases), total_actual_low), 6),
        "union_low_count_avg": round(mean(int(row["union_low_count"]) for row in rows), 4),
        "union_low_hits_avg": round(mean(int(row["union_low_hits"]) for row in rows), 4),
        "low12_hits_avg": round(mean(int(row["low12_hits"]) for row in rows), 4),
        "rows": rows,
    }


def low_count_tail_probability(period_count: int, threshold: int) -> float:
    single = single_draw_low_distribution()
    distribution = [1.0]
    for _ in range(period_count):
        distribution = convolve(distribution, single)
    return sum(distribution[threshold:])


def single_draw_low_distribution() -> list[float]:
    dist = [0.0] * (DRAW_SIZE + 1)
    denom = math.comb(MAX_NUMBER, DRAW_SIZE)
    for hits in range(DRAW_SIZE + 1):
        dist[hits] = math.comb(LOW_COUNT, hits) * math.comb(MAX_NUMBER - LOW_COUNT, DRAW_SIZE - hits) / denom
    return dist


def convolve(left: list[float], right: list[float]) -> list[float]:
    output = [0.0] * (len(left) + len(right) - 1)
    for left_index, left_value in enumerate(left):
        for right_index, right_value in enumerate(right):
            output[left_index + right_index] += left_value * right_value
    return output


def build_summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage148 - Current State Neighbor Probe", ""]
    lines.extend(low_decomposition_lines(payload["low_decomposition"]))
    lines.extend(walk_lines(payload["walk_forward_neighbors"]))
    lines.extend(current_lines(payload["current_state"]))
    return "\n".join(lines) + "\n"


def low_decomposition_lines(row: Mapping[str, object]) -> list[str]:
    return [
        "## Low Decomposition",
        "",
        f"- actual low avg: `{row['actual_low_avg']}`, total: `{row['actual_low_total']}`",
        f"- actual low tail p: `{row['actual_low_tail_p']}`",
        f"- union low count avg: `{row['union_low_count_avg']}`",
        f"- union low hits avg: `{row['union_low_hits_avg']}`",
        f"- low12 hits avg: `{row['low12_hits_avg']}`",
        "",
    ]


def walk_lines(walk: Mapping[str, object]) -> list[str]:
    lines = ["## Walk-forward Neighbor Selector", "", "| k | avg | excess | ge4 | ge5 | choices |", "|---|---:|---:|---:|---:|---|"]
    for key, row in walk.items():
        summary = row["summary"]
        lines.append(
            f"| {key} | {summary['avg_hits']:.3f} | {summary['avg_excess_vs_union_random']:.3f} | "
            f"{summary['ge4']} | {summary['ge5']} | `{row['choice_frequency']}` |"
        )
    lines.append("")
    return lines


def current_lines(current: Mapping[str, object]) -> list[str]:
    lines = [
        "## Current State",
        "",
        f"- target: `{current['target']}`",
        f"- features: `{current['features']}`",
        "",
        "| k | selector | neighbor periods | neighbor avg | pool12 |",
        "|---|---|---|---:|---|",
    ]
    for key, row in current["by_k"].items():
        pool = format_numbers(row["pool12"])
        periods = " ".join(row["neighbor_periods"])
        avg = row["neighbor_summary"]["avg_hits"]
        lines.append(f"| {key} | {row['selector']} | {periods} | {avg:.3f} | `{pool}` |")
    lines.append("")
    return lines


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
