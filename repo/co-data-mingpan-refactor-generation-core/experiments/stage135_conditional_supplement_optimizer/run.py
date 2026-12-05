"""Stage135: conditional optimizer for tiny derived supplement pools."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE134_PATH = ROOT / "experiments" / "stage134_minimal_derived_supplement" / "run.py"
RESULTS_PATH = DIR / "conditional_supplement_results.json"
SUMMARY_PATH = DIR / "summary.md"

SELECTOR = "fushi_return"
SET_SIZE = 6
TOP_ROWS = 20
VALIDATION_TAIL = 80

DEPTHS = (1, 2, 3, 4)
POOL_SIZES = (1, 2, 3)
AGREEMENT_BONUSES = (0.0, 0.5)
SUPPLEMENT_WEIGHTS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
SUPPLEMENT_BONUSES = (-2.0, -1.5, -1.0, -0.5, 0.0)


@dataclass(frozen=True)
class BlendProfile:
    name: str
    families: tuple[str, ...]


@dataclass(frozen=True)
class GateSpec:
    kind: str
    threshold: float


@dataclass(frozen=True)
class CandidateRule:
    profile: BlendProfile
    depth: int
    agreement_bonus: float


@dataclass(frozen=True)
class CandidateBundle:
    ranked: tuple[int, ...]
    scores: dict[int, float]
    best_strength: float


@dataclass(frozen=True)
class SearchItem:
    source: object
    base_entries: tuple[tuple[int, float], ...]
    draw: set[int]
    margin: float
    baseline_overlap: int


@dataclass(frozen=True)
class SearchSpec:
    rule: CandidateRule
    pool_size: int
    weight: float
    bonus: float
    gate: GateSpec


@dataclass(frozen=True)
class EvalRow:
    spec: SearchSpec
    metrics: dict
    head_metrics: dict
    tail_metrics: dict
    diagnostics: dict


BLENDS = (
    BlendProfile("bridge", ("bridge",)),
    BlendProfile("tail10", ("tail10",)),
    BlendProfile("neighbor1", ("neighbor1",)),
    BlendProfile("bridge_endpoint", ("bridge", "endpoint")),
    BlendProfile("bridge_neighbor1", ("bridge", "neighbor1")),
    BlendProfile("bridge_tail10", ("bridge", "tail10")),
    BlendProfile("tail10_neighbor1", ("tail10", "neighbor1")),
)

GATES = (
    GateSpec("always", 0.0),
    GateSpec("margin_le", 0.25),
    GateSpec("margin_le", 0.5),
    GateSpec("margin_le", 0.75),
    GateSpec("strength_ge", 2.0),
)


def load_stage134_module():
    spec = importlib.util.spec_from_file_location("stage134_supplement", STAGE134_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {STAGE134_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


stage134 = load_stage134_module()


def build_search_items(prepared_contexts) -> list[SearchItem]:
    items = []
    for prepared in prepared_contexts:
        scores = prepared.selector_scores[SELECTOR]
        ranked_scores = sorted(scores.values(), reverse=True)
        margin = ranked_scores[SET_SIZE - 1] - ranked_scores[SET_SIZE]
        entries = tuple(scores.items())
        baseline_ticket = ticket_from_entries(entries)
        baseline_overlap = overlap(prepared.draw, baseline_ticket)
        items.append(SearchItem(prepared, entries, prepared.draw, margin, baseline_overlap))
    return items


def build_candidate_bundle(item: SearchItem, rule: CandidateRule) -> CandidateBundle:
    scores: Counter[int] = Counter()
    hits: Counter[int] = Counter()
    for family in rule.profile.families:
        raw_scores = item.source.cases[(family, 4)].scores
        for number in top_family_numbers(raw_scores, rule.depth):
            scores[number] += raw_scores[number]
            hits[number] += 1
    apply_agreement_bonus(scores, hits, rule.agreement_bonus)
    ranked = tuple(sorted(scores, key=lambda number: (-scores[number], number)))
    best_strength = scores[ranked[0]] if ranked else float("-inf")
    return CandidateBundle(ranked, dict(scores), best_strength)


def top_family_numbers(scores: dict[int, float], depth: int) -> list[int]:
    ranked = sorted(scores, key=lambda number: (-scores[number], number))
    return ranked[:depth]


def apply_agreement_bonus(scores: Counter[int], hits: Counter[int], bonus: float) -> None:
    for number, hit_count in hits.items():
        scores[number] += bonus * (hit_count - 1)


def gate_passes(item: SearchItem, bundle: CandidateBundle, gate: GateSpec) -> bool:
    if gate.kind == "always":
        return True
    if gate.kind == "margin_le":
        return item.margin <= gate.threshold
    if gate.kind == "strength_ge":
        return bundle.best_strength >= gate.threshold
    raise ValueError(f"unknown gate: {gate.kind}")


def select_ticket(item: SearchItem, bundle: CandidateBundle, spec: SearchSpec) -> list[int]:
    entries = list(item.base_entries)
    if gate_passes(item, bundle, spec.gate):
        entries.extend(scored_supplements(bundle, spec))
    return ticket_from_entries(entries)


def ticket_from_entries(entries) -> list[int]:
    chosen = sorted(entries, key=lambda entry: (-entry[1], entry[0]))[:SET_SIZE]
    return [number for number, _score in chosen]


def scored_supplements(bundle: CandidateBundle, spec: SearchSpec) -> list[tuple[int, float]]:
    selected = bundle.ranked[: spec.pool_size]
    return [
        (number, bundle.scores[number] * spec.weight + spec.bonus)
        for number in selected
    ]


def overlap(draw: set[int], ticket: list[int]) -> int:
    return len(set(ticket).intersection(draw))


def metrics_from_overlaps(overlaps: list[int]) -> dict:
    returns = [stage134.fushi.fushi6_return(value) for value in overlaps]
    stake = len(overlaps) * stage134.fushi.STAKE_YUAN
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


def evaluate_spec(data: tuple[list[SearchItem], dict[CandidateRule, list[CandidateBundle]]], spec: SearchSpec) -> EvalRow:
    items, bundle_map = data
    overlaps = []
    selected_counts: Counter[int] = Counter()
    hit_counts: Counter[int] = Counter()
    delta_counts: Counter[str] = Counter()
    for item, bundle in zip(items, bundle_map[spec.rule]):
        ticket = select_ticket(item, bundle, spec)
        selected = set(ticket).intersection(bundle.ranked[: spec.pool_size])
        current_overlap = overlap(item.draw, ticket)
        update_delta_counts(delta_counts, item.baseline_overlap, current_overlap)
        selected_counts[len(selected)] += 1
        hit_counts[len(selected.intersection(item.draw))] += 1
        overlaps.append(current_overlap)
    split_at = len(overlaps) - VALIDATION_TAIL
    diagnostics = {
        "selected_supplement_counts": dict(sorted(selected_counts.items())),
        "selected_supplement_hit_counts": dict(sorted(hit_counts.items())),
        "baseline_delta_counts": dict(sorted(delta_counts.items())),
    }
    return EvalRow(
        spec=spec,
        metrics=metrics_from_overlaps(overlaps),
        head_metrics=metrics_from_overlaps(overlaps[:split_at]),
        tail_metrics=metrics_from_overlaps(overlaps[split_at:]),
        diagnostics=diagnostics,
    )


def baseline_row(items: list[SearchItem]) -> dict:
    overlaps = [item.baseline_overlap for item in items]
    split_at = len(overlaps) - VALIDATION_TAIL
    return {
        "selector": SELECTOR,
        "full": metrics_from_overlaps(overlaps),
        "head": metrics_from_overlaps(overlaps[:split_at]),
        "tail": metrics_from_overlaps(overlaps[split_at:]),
    }


def update_delta_counts(delta_counts: Counter[str], baseline_hit: int, current_hit: int) -> None:
    delta = current_hit - baseline_hit
    if baseline_hit < 5 <= current_hit:
        delta_counts["ge5_gained_periods"] += 1
    if current_hit < 5 <= baseline_hit:
        delta_counts["ge5_lost_periods"] += 1
    if delta > 0:
        delta_counts["better_periods"] += 1
        delta_counts["hit_gain"] += delta
        return
    if delta < 0:
        delta_counts["worse_periods"] += 1
        delta_counts["hit_loss"] += -delta
        return
    delta_counts["same_periods"] += 1


def build_candidate_rules() -> list[CandidateRule]:
    rules = []
    for profile in BLENDS:
        for depth in DEPTHS:
            for agreement_bonus in AGREEMENT_BONUSES:
                rules.append(CandidateRule(profile, depth, agreement_bonus))
    return rules


def build_bundle_map(items: list[SearchItem], rules: list[CandidateRule]) -> dict[CandidateRule, list[CandidateBundle]]:
    bundle_map = {}
    for rule in rules:
        bundle_map[rule] = [build_candidate_bundle(item, rule) for item in items]
    return bundle_map


def iter_specs(rules: list[CandidateRule]):
    for rule in rules:
        max_pool_size = min(max(POOL_SIZES), len(rule.profile.families) * rule.depth)
        for pool_size in POOL_SIZES:
            if pool_size > max_pool_size:
                continue
            for weight in SUPPLEMENT_WEIGHTS:
                for bonus in SUPPLEMENT_BONUSES:
                    for gate in GATES:
                        yield SearchSpec(rule, pool_size, weight, bonus, gate)


def update_top(rows: list[EvalRow], row: EvalRow, objective: str) -> list[EvalRow]:
    rows.append(row)
    rows.sort(key=lambda value: sort_key(value, objective), reverse=True)
    return rows[:TOP_ROWS]


def sort_key(row: EvalRow, objective: str) -> tuple:
    metrics = row.metrics
    if objective == "ge5":
        return (metrics["ge5"], metrics["ge4"], metrics["total_return"], -row.spec.pool_size)
    if objective == "return":
        return (metrics["total_return"], metrics["ge5"], metrics["ge4"], -row.spec.pool_size)
    if objective == "balanced":
        return (metrics["ge5"], metrics["total_return"], metrics["avg"], -row.spec.pool_size)
    raise ValueError(f"unknown objective: {objective}")


def run_search(items: list[SearchItem], min_balanced_ge4: int) -> dict[str, list[EvalRow]]:
    rules = build_candidate_rules()
    data = (items, build_bundle_map(items, rules))
    top_ge5: list[EvalRow] = []
    top_return: list[EvalRow] = []
    top_balanced: list[EvalRow] = []
    for spec in iter_specs(rules):
        row = evaluate_spec(data, spec)
        top_ge5 = update_top(top_ge5, row, "ge5")
        top_return = update_top(top_return, row, "return")
        if row.metrics["ge4"] >= min_balanced_ge4:
            top_balanced = update_top(top_balanced, row, "balanced")
    return {"ge5": top_ge5, "return": top_return, "balanced": top_balanced}


def row_to_dict(row: EvalRow) -> dict:
    spec = row.spec
    return {
        "profile": spec.rule.profile.name,
        "families": list(spec.rule.profile.families),
        "depth": spec.rule.depth,
        "pool_size": spec.pool_size,
        "agreement_bonus": spec.rule.agreement_bonus,
        "weight": spec.weight,
        "bonus": spec.bonus,
        "gate": {"kind": spec.gate.kind, "threshold": spec.gate.threshold},
        "full": row.metrics,
        "head": row.head_metrics,
        "tail": row.tail_metrics,
        "diagnostics": row.diagnostics,
    }


def build_payload() -> dict:
    prepared_contexts = stage134.prepare_contexts(stage134.chart.load_contexts())
    items = build_search_items(prepared_contexts)
    baseline = baseline_row(items)
    top_rows = run_search(items, baseline["full"]["ge4"])
    return {
        "meta": {
            "n_periods": len(items),
            "selector": SELECTOR,
            "validation_tail": VALIDATION_TAIL,
            "rule": "supplement numbers are generated only from the original Stage126 pool",
        },
        "baseline": baseline,
        "top_ge5": [row_to_dict(row) for row in top_rows["ge5"]],
        "top_balanced": [row_to_dict(row) for row in top_rows["balanced"]],
        "top_return": [row_to_dict(row) for row in top_rows["return"]],
    }


def build_summary(payload: dict) -> str:
    baseline = payload["baseline"]["full"]
    lines = [
        "# Stage135 - Conditional Supplement Optimizer",
        "",
        payload["meta"]["rule"],
        "",
        f"Baseline {SELECTOR}: ge5={baseline['ge5']}, ge4={baseline['ge4']}, "
        f"avg={baseline['avg']}, return={baseline['total_return']}, ROI={baseline['roi']:.3f}.",
        "",
        "## Best GE5",
        "",
        format_sentence(payload["top_ge5"][0]),
        "",
        "## Best Balanced",
        "",
        format_sentence(payload["top_balanced"][0]),
        "",
        "## Best Return",
        "",
        format_sentence(payload["top_return"][0]),
        "",
        "## GE5 Top",
        "",
        table_header(),
    ]
    lines.extend(format_table(row) for row in payload["top_ge5"][:10])
    lines.extend(["", "## Balanced Top", "", table_header()])
    lines.extend(format_table(row) for row in payload["top_balanced"][:10])
    lines.extend(["", "## Return Top", "", table_header()])
    lines.extend(format_table(row) for row in payload["top_return"][:10])
    return "\n".join(lines) + "\n"


def format_sentence(row: dict) -> str:
    full = row["full"]
    tail = row["tail"]
    gate = row["gate"]
    return (
        f"{row['profile']} depth={row['depth']} pool={row['pool_size']} "
        f"agree={row['agreement_bonus']} w={row['weight']} b={row['bonus']} "
        f"gate={gate['kind']}:{gate['threshold']}: "
        f"full ge5={full['ge5']}, ge4={full['ge4']}, return={full['total_return']}, "
        f"ROI={full['roi']:.3f}; tail80 ge5={tail['ge5']}, ge4={tail['ge4']}."
    )


def table_header() -> str:
    return (
        "| profile | depth | pool | agree | gate | w | b | ge5 | ge4 | avg | return | ROI | "
        "tail80 ge5 | tail80 ge4 |\n"
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )


def format_table(row: dict) -> str:
    full = row["full"]
    tail = row["tail"]
    gate = row["gate"]
    gate_text = f"{gate['kind']}:{gate['threshold']}"
    return (
        f"| {row['profile']} | {row['depth']} | {row['pool_size']} | "
        f"{row['agreement_bonus']:.2f} | {gate_text} | "
        f"{row['weight']:.2f} | {row['bonus']:.2f} | {full['ge5']} | {full['ge4']} | "
        f"{full['avg']:.3f} | {full['total_return']} | {full['roi']:.3f} | "
        f"{tail['ge5']} | {tail['ge4']} |"
    )


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    best = payload["top_ge5"][0]
    print(
        f"best_ge5={best['profile']} depth={best['depth']} pool={best['pool_size']} "
        f"ge5={best['full']['ge5']} ge4={best['full']['ge4']} return={best['full']['total_return']}"
    )
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
