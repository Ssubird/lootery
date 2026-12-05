"""Stage134: minimal derived supplement pool before selecting 6-code fushi."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE132_PATH = ROOT / "experiments" / "stage132_fushi6_pso_optimizer" / "run.py"
RESULTS_PATH = DIR / "minimal_supplement_results.json"
SUMMARY_PATH = DIR / "summary.md"

KENO_MIN = 1
KENO_MAX = 80
MIRROR_SUM = KENO_MAX + 1
SET_SIZE = 6
SUPPLEMENT_SIZES = (1, 2, 3, 4)
SUPPLEMENT_QUOTAS = (1, 2)
SUPPLEMENT_WEIGHTS = (0.25, 0.5, 1.0, 1.5, 2.0)
SUPPLEMENT_BONUSES = (-2.0, -1.0, 0.0, 1.0, 2.0)
TOP_ROWS = 18
PAIR_GAP_MAX = 5
TAIL_STEPS = (10, 20)
NEIGHBOR_STEPS = (1, 2)

BASE_SELECTORS = {
    "stable_ge4": {"count_z": 1.0, "run_body3_z": -2.0},
    "fushi_return": {"count_z": 1.0, "score_z": 1.0, "run_body3_z": -1.0, "mirror_rank5_z": -1.0},
    "rankline": {"count_z": 1.0, "score_z": 1.0, "rank_line8_z": 1.0},
}


@dataclass(frozen=True)
class SupplementCase:
    name: str
    k: int
    scores: dict[int, float]


@dataclass(frozen=True)
class PreparedContext:
    ctx: object
    pool_numbers: set[int]
    draw: set[int]
    cases: dict[tuple[str, int], SupplementCase]
    selector_scores: dict[str, dict[int, float]]


@dataclass(frozen=True)
class CandidateSink:
    ctx: object
    scores: Counter[int]
    pool_numbers: set[int]


@dataclass(frozen=True)
class RunEndpointInput:
    sink: CandidateSink
    run: list[int]
    anchors: dict[int, float]


@dataclass(frozen=True)
class SelectionSpec:
    case: SupplementCase
    selector_scores: dict[int, float]
    quota: int


@dataclass(frozen=True)
class EvalSpec:
    family: str
    k: int
    selector: str
    quota: int


@dataclass(frozen=True)
class AdaptiveSpec:
    family: str
    k: int
    selector: str
    supp_weight: float
    supp_bonus: float


@dataclass(frozen=True)
class AdaptiveSelection:
    case: SupplementCase
    selector_scores: dict[int, float]
    supp_weight: float
    supp_bonus: float


@dataclass(frozen=True)
class EvalRow:
    mode: str
    name: str
    k: int
    selector: str
    quota: int
    metrics: dict
    params: dict[str, float] | None = None


def load_stage132_module():
    spec = importlib.util.spec_from_file_location("stage132_fushi", STAGE132_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {STAGE132_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fushi = load_stage132_module()
base = fushi.base
chart = base.chart


def pool(ctx) -> set[int]:
    return set(chart.pool(ctx))


def draw_set(ctx) -> set[int]:
    return chart.draw_set(ctx)


def anchor_values(ctx) -> dict[int, float]:
    table = base.merged_feature_table(ctx)
    return {
        number: table["count_z"][number] + table["score_z"][number] - table["run_body3_z"][number]
        for number in chart.pool(ctx)
    }


def add_candidate(sink: CandidateSink, number: int, value: float) -> None:
    if number < KENO_MIN or number > KENO_MAX or number in sink.pool_numbers:
        return
    sink.scores[number] += value


def neighbour_scores(ctx, anchors: dict[int, float], step: int) -> dict[int, float]:
    scores: Counter[int] = Counter()
    sink = CandidateSink(ctx, scores, pool(ctx))
    for number, value in anchors.items():
        add_candidate(sink, number - step, value)
        add_candidate(sink, number + step, value)
    return dict(scores)


def mirror_scores(ctx, anchors: dict[int, float]) -> dict[int, float]:
    scores: Counter[int] = Counter()
    sink = CandidateSink(ctx, scores, pool(ctx))
    for number, value in anchors.items():
        add_candidate(sink, MIRROR_SUM - number, value)
    return dict(scores)


def tail_scores(ctx, anchors: dict[int, float], step: int) -> dict[int, float]:
    scores: Counter[int] = Counter()
    sink = CandidateSink(ctx, scores, pool(ctx))
    for number, value in anchors.items():
        for signed in (-step, step):
            add_candidate(sink, number + signed, value)
    return dict(scores)


def bridge_scores(ctx, anchors: dict[int, float]) -> dict[int, float]:
    scores: Counter[int] = Counter()
    numbers = sorted(chart.pool(ctx))
    sink = CandidateSink(ctx, scores, set(numbers))
    for left, right in zip(numbers, numbers[1:]):
        gap = right - left
        if 1 < gap <= PAIR_GAP_MAX:
            value = (anchors[left] + anchors[right]) / gap
            for candidate in range(left + 1, right):
                add_candidate(sink, candidate, value)
    return dict(scores)


def endpoint_scores(ctx, anchors: dict[int, float]) -> dict[int, float]:
    scores: Counter[int] = Counter()
    numbers = sorted(chart.pool(ctx))
    sink = CandidateSink(ctx, scores, set(numbers))
    current_run: list[int] = []
    for number in numbers:
        if not current_run or number == current_run[-1] + 1:
            current_run.append(number)
            continue
        add_run_endpoints(RunEndpointInput(sink, current_run, anchors))
        current_run = [number]
    add_run_endpoints(RunEndpointInput(sink, current_run, anchors))
    return dict(scores)


def add_run_endpoints(data: RunEndpointInput) -> None:
    if len(data.run) < 2:
        return
    value = sum(data.anchors[number] for number in data.run) / len(data.run)
    add_candidate(data.sink, data.run[0] - 1, value)
    add_candidate(data.sink, data.run[-1] + 1, value)


def hybrid_scores(ctx, anchors: dict[int, float]) -> dict[int, float]:
    merged: Counter[int] = Counter()
    families = [
        neighbour_scores(ctx, anchors, 1),
        neighbour_scores(ctx, anchors, 2),
        mirror_scores(ctx, anchors),
        tail_scores(ctx, anchors, 10),
        bridge_scores(ctx, anchors),
        endpoint_scores(ctx, anchors),
    ]
    for scores in families:
        for number, value in scores.items():
            merged[number] += value
    return dict(merged)


def supplement_cases(ctx) -> list[SupplementCase]:
    anchors = anchor_values(ctx)
    raw = {
        "neighbor1": neighbour_scores(ctx, anchors, 1),
        "neighbor2": neighbour_scores(ctx, anchors, 2),
        "mirror": mirror_scores(ctx, anchors),
        "tail10": tail_scores(ctx, anchors, 10),
        "tail20": tail_scores(ctx, anchors, 20),
        "bridge": bridge_scores(ctx, anchors),
        "endpoint": endpoint_scores(ctx, anchors),
        "hybrid": hybrid_scores(ctx, anchors),
    }
    cases: list[SupplementCase] = []
    for name, scores in raw.items():
        for k in SUPPLEMENT_SIZES:
            cases.append(SupplementCase(name, k, scores))
    return cases


def top_supplements(case: SupplementCase) -> list[int]:
    ranked = sorted(case.scores, key=lambda number: (-case.scores[number], number))
    return ranked[:case.k]


def original_score_sets(ctx) -> dict[str, dict[int, float]]:
    table = base.merged_feature_table(ctx)
    numbers = chart.pool(ctx)
    score_sets = {}
    for selector, spec in BASE_SELECTORS.items():
        score_sets[selector] = {
            number: sum(table[name][number] * weight for name, weight in spec.items())
            for number in numbers
        }
    return score_sets


def select_ticket(spec: SelectionSpec) -> list[int]:
    supplements = top_supplements(spec.case)[:spec.quota]
    originals = sorted(spec.selector_scores, key=lambda number: (-spec.selector_scores[number], number))
    chosen = list(supplements)
    for number in originals:
        if len(chosen) >= SET_SIZE:
            break
        chosen.append(number)
    return chosen


def select_adaptive_ticket(selection: AdaptiveSelection) -> list[int]:
    scores = dict(selection.selector_scores)
    for number in top_supplements(selection.case):
        scores[number] = selection.case.scores[number] * selection.supp_weight + selection.supp_bonus
    return sorted(scores, key=lambda number: (-scores[number], number))[:SET_SIZE]


def overlap(draw: set[int], numbers: list[int]) -> int:
    return len(set(numbers).intersection(draw))


def metrics_from_overlaps(overlaps: list[int]) -> dict:
    returns = [fushi.fushi6_return(value) for value in overlaps]
    stake = len(overlaps) * fushi.STAKE_YUAN
    return {
        "n_periods": len(overlaps),
        "avg": round(mean(overlaps), 4),
        "ge3": sum(value >= 3 for value in overlaps),
        "ge4": sum(value >= 4 for value in overlaps),
        "ge5": sum(value >= 5 for value in overlaps),
        "zero": overlaps.count(0),
        "min": min(overlaps),
        "max": max(overlaps),
        "exact": sum(value == SET_SIZE for value in overlaps),
        "total_return": sum(returns),
        "roi": round(sum(returns) / stake - 1.0, 6),
        "max_return": max(returns),
    }


def augmented_oracle_overlap(prepared: PreparedContext, case: SupplementCase) -> int:
    augmented = prepared.pool_numbers.union(top_supplements(case))
    return min(len(augmented.intersection(prepared.draw)), SET_SIZE)


def evaluate_oracle(prepared_contexts, family: str, k: int) -> EvalRow:
    overlaps = []
    for prepared in prepared_contexts:
        case = prepared.cases[(family, k)]
        overlaps.append(augmented_oracle_overlap(prepared, case))
    return EvalRow("augmented_oracle", family, k, "-", 0, metrics_from_overlaps(overlaps))


def evaluate_original_oracle(prepared_contexts) -> EvalRow:
    overlaps = [
        min(len(prepared.pool_numbers.intersection(prepared.draw)), SET_SIZE)
        for prepared in prepared_contexts
    ]
    return EvalRow("original_oracle", "none", 0, "-", 0, metrics_from_overlaps(overlaps))


def evaluate_selector(prepared_contexts, spec: EvalSpec) -> EvalRow:
    overlaps = []
    for prepared in prepared_contexts:
        case = prepared.cases[(spec.family, spec.k)]
        selection = SelectionSpec(case, prepared.selector_scores[spec.selector], spec.quota)
        overlaps.append(overlap(prepared.draw, select_ticket(selection)))
    return EvalRow("two_stage_selector", spec.family, spec.k, spec.selector, spec.quota, metrics_from_overlaps(overlaps))


def evaluate_adaptive(prepared_contexts, spec: AdaptiveSpec) -> EvalRow:
    overlaps = []
    for prepared in prepared_contexts:
        case = prepared.cases[(spec.family, spec.k)]
        selection = AdaptiveSelection(case, prepared.selector_scores[spec.selector], spec.supp_weight, spec.supp_bonus)
        chosen = select_adaptive_ticket(selection)
        overlaps.append(overlap(prepared.draw, chosen))
    params = {"supp_weight": spec.supp_weight, "supp_bonus": spec.supp_bonus}
    return EvalRow("adaptive_rank_selector", spec.family, spec.k, spec.selector, -1, metrics_from_overlaps(overlaps), params)


def baseline_rows(prepared_contexts) -> list[EvalRow]:
    rows = []
    for selector in BASE_SELECTORS:
        overlaps = []
        for prepared in prepared_contexts:
            scores = prepared.selector_scores[selector]
            chosen = sorted(scores, key=lambda number: (-scores[number], number))[:SET_SIZE]
            overlaps.append(overlap(prepared.draw, chosen))
        rows.append(EvalRow("baseline_original_pool", "none", 0, selector, 0, metrics_from_overlaps(overlaps)))
    return rows


def build_payload() -> dict:
    contexts = chart.load_contexts()
    families = ("neighbor1", "neighbor2", "mirror", "tail10", "tail20", "bridge", "endpoint", "hybrid")
    prepared_contexts = prepare_contexts(contexts)
    baseline = baseline_rows(prepared_contexts)
    original_oracle = evaluate_original_oracle(prepared_contexts)
    oracle = [evaluate_oracle(prepared_contexts, family, k) for family in families for k in SUPPLEMENT_SIZES]
    selected = [
        evaluate_selector(prepared_contexts, EvalSpec(family, k, selector, quota))
        for family in families
        for k in SUPPLEMENT_SIZES
        for selector in BASE_SELECTORS
        for quota in SUPPLEMENT_QUOTAS
        if quota <= k
    ]
    adaptive = [
        evaluate_adaptive(prepared_contexts, AdaptiveSpec(family, k, selector, weight, bonus))
        for family in families
        for k in SUPPLEMENT_SIZES
        for selector in BASE_SELECTORS
        for weight in SUPPLEMENT_WEIGHTS
        for bonus in SUPPLEMENT_BONUSES
    ]
    rows = baseline + [original_oracle] + oracle + selected
    rows.extend(adaptive)
    return {
        "meta": {
            "n_periods": len(contexts),
            "supplement_sizes": list(SUPPLEMENT_SIZES),
            "supplement_families": list(families),
            "rule": "all supplement numbers are generated only from the original Stage126 pool",
        },
        "original_oracle": row_to_dict(original_oracle),
        "baseline": [row_to_dict(row) for row in baseline],
        "oracle_top": [row_to_dict(row) for row in sort_rows(oracle)[:TOP_ROWS]],
        "selector_top": [row_to_dict(row) for row in sort_rows(selected)[:TOP_ROWS]],
        "adaptive_top": [row_to_dict(row) for row in sort_rows(adaptive)[:TOP_ROWS]],
        "all_rows": [row_to_dict(row) for row in sort_rows(rows)],
    }


def prepare_contexts(contexts) -> list[PreparedContext]:
    prepared_contexts = []
    for ctx in contexts:
        cases = {(case.name, case.k): case for case in supplement_cases(ctx)}
        prepared_contexts.append(
            PreparedContext(
                ctx=ctx,
                pool_numbers=pool(ctx),
                draw=draw_set(ctx),
                cases=cases,
                selector_scores=original_score_sets(ctx),
            )
        )
    return prepared_contexts


def sort_rows(rows: list[EvalRow]) -> list[EvalRow]:
    return sorted(rows, key=lambda row: (-row.metrics["ge5"], -row.metrics["ge4"], -row.metrics["total_return"], row.k))


def row_to_dict(row: EvalRow) -> dict:
    return {
        "mode": row.mode,
        "family": row.name,
        "k": row.k,
        "selector": row.selector,
        "quota": row.quota,
        "params": row.params or {},
        **row.metrics,
    }


def build_summary(payload: dict) -> str:
    original_oracle = payload["original_oracle"]
    best_oracle = payload["oracle_top"][0]
    best_selector = payload["selector_top"][0]
    best_adaptive = payload["adaptive_top"][0]
    lines = [
        "# Stage134 — Minimal Derived Supplement Pool",
        "",
        payload["meta"]["rule"],
        "",
        "## Original Pool Oracle",
        "",
        format_sentence(original_oracle),
        "",
        "## Best Augmented Oracle",
        "",
        format_sentence(best_oracle),
        "",
        "## Best Practical Two-Stage Selector",
        "",
        format_sentence(best_selector),
        "",
        "## Best Adaptive Selector",
        "",
        format_sentence(best_adaptive),
        "",
        "## Oracle Top",
        "",
        "| family | k | ge5 | ge4 | avg | return | ROI |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(format_table(row) for row in payload["oracle_top"][:10])
    lines.extend(["", "## Selector Top", "", "| family | k | selector | quota | ge5 | ge4 | avg | return | ROI |", "|---|---:|---|---:|---:|---:|---:|---:|---:|"])
    lines.extend(format_selector_table(row) for row in payload["selector_top"][:12])
    lines.extend(["", "## Adaptive Top", "", "| family | k | selector | weight | bonus | ge5 | ge4 | avg | return | ROI |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    lines.extend(format_adaptive_table(row) for row in payload["adaptive_top"][:12])
    lines.extend(["", "## Baseline", "", "| selector | ge5 | ge4 | avg | return | ROI |", "|---|---:|---:|---:|---:|---:|"])
    for row in payload["baseline"]:
        lines.append(f"| {row['selector']} | {row['ge5']} | {row['ge4']} | {row['avg']:.3f} | {row['total_return']} | {row['roi']:.3f} |")
    return "\n".join(lines) + "\n"


def format_sentence(row: dict) -> str:
    return (
        f"{row['family']} k={row['k']} selector={row['selector']} quota={row['quota']}: "
        f"ge5={row['ge5']}, ge4={row['ge4']}, avg={row['avg']}, "
        f"return={row['total_return']}, ROI={row['roi']:.3f}."
    )


def format_table(row: dict) -> str:
    return f"| {row['family']} | {row['k']} | {row['ge5']} | {row['ge4']} | {row['avg']:.3f} | {row['total_return']} | {row['roi']:.3f} |"


def format_selector_table(row: dict) -> str:
    return (
        f"| {row['family']} | {row['k']} | {row['selector']} | {row['quota']} | "
        f"{row['ge5']} | {row['ge4']} | {row['avg']:.3f} | {row['total_return']} | {row['roi']:.3f} |"
    )


def format_adaptive_table(row: dict) -> str:
    params = row["params"]
    return (
        f"| {row['family']} | {row['k']} | {row['selector']} | {params['supp_weight']:.2f} | "
        f"{params['supp_bonus']:.2f} | {row['ge5']} | {row['ge4']} | {row['avg']:.3f} | "
        f"{row['total_return']} | {row['roi']:.3f} |"
    )


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    best = payload["selector_top"][0]
    print(
        f"best_selector={best['family']} k={best['k']} selector={best['selector']} "
        f"quota={best['quota']} ge5={best['ge5']} ge4={best['ge4']} return={best['total_return']}"
    )
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
