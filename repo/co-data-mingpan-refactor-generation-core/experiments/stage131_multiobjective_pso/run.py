"""Stage131: multi-objective PSO over Stage126 pool-selection feature space."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE129_PATH = ROOT / "experiments" / "stage129_chartline_rule_search" / "run.py"
RESULTS_PATH = DIR / "pso_results.json"
SUMMARY_PATH = DIR / "summary.md"

SET_SIZE = 6
PAIR_SIZE = 2
DISCOVERY_PERIODS = 120
PARTICLE_COUNT = 40
ITERATIONS = 70
ARCHIVE_LIMIT = 40
POSITION_LIMIT = 3.0
VELOCITY_LIMIT = 0.75
INERTIA = 0.62
COGNITIVE = 1.35
SOCIAL = 1.35
RNG_SEED = 20260613
TAIL_MOD = 10
ZONE_SIZE = 20
LOW_HIGH_SPLIT = 40
BALANCE_TARGET = SET_SIZE // 2
RECENT_LONG_WINDOW = 21
REPORT_ROWS = 16

NUMBER_FEATURES = (
    "count_z",
    "score_z",
    "run_body3_z",
    "rank_line8_z",
    "run_endpoint1_z",
    "run_endpoint3_z",
    "run_bridge1_z",
    "hot21_z",
    "gap_z",
    "fib_gap_z",
    "prime_gap_z",
    "mirror_rank5_z",
    "zone_line5_z",
    "tail_line5_z",
)
TICKET_FEATURES = (
    "tail_diversity",
    "zone_coverage",
    "parity_balance",
    "low_high_balance",
    "adjacency_count",
    "smooth_gaps",
    "repeat1_count",
)
ALL_FEATURES = NUMBER_FEATURES + TICKET_FEATURES


@dataclass(frozen=True)
class PeriodData:
    period: str
    combo_numbers: list[tuple[int, ...]]
    combo_number_matrix: np.ndarray
    combo_ticket_matrix: np.ndarray
    combo_overlaps: np.ndarray


@dataclass(frozen=True)
class Candidate:
    position: np.ndarray
    metrics: dict
    objectives: tuple[float, ...]


@dataclass(frozen=True)
class SplitData:
    periods: list[PeriodData]
    nulls: dict


@dataclass(frozen=True)
class SwarmState:
    positions: np.ndarray
    velocities: np.ndarray


@dataclass(frozen=True)
class MoveStep:
    leader: Candidate
    r1: np.ndarray
    r2: np.ndarray


def load_stage129_module():
    spec = importlib.util.spec_from_file_location("stage129_chartline", STAGE129_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {STAGE129_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


chart = load_stage129_module()


def history_counts(ctx, window: int) -> Counter[int]:
    counts: Counter[int] = Counter()
    for draw in ctx.prior_draws[-window:]:
        counts.update(draw)
    return counts


def gap_feature(ctx) -> dict[int, float]:
    gaps = chart.gap_since_seen(ctx)
    return chart.z_normalize({number: float(gap) for number, gap in gaps.items()})


def hot21_feature(ctx) -> dict[int, float]:
    counts = history_counts(ctx, RECENT_LONG_WINDOW)
    return chart.z_normalize({number: float(counts[number]) for number in chart.pool(ctx)})


def merged_feature_table(ctx) -> dict[str, dict[int, float]]:
    table = chart.feature_table(ctx)
    table["gap_z"] = gap_feature(ctx)
    table["hot21_z"] = hot21_feature(ctx)
    return table


def build_period_data(ctx) -> PeriodData:
    table = merged_feature_table(ctx)
    combos = list(combinations(chart.pool(ctx), SET_SIZE))
    number_matrix = np.array([number_features(combo, table) for combo in combos], dtype=float)
    ticket_matrix = np.array([ticket_features(ctx, combo) for combo in combos], dtype=float)
    overlaps = np.array([len(set(combo).intersection(chart.draw_set(ctx))) for combo in combos], dtype=int)
    return PeriodData(str(ctx.record["period"]), combos, number_matrix, ticket_matrix, overlaps)


def number_features(combo: tuple[int, ...], table: dict) -> list[float]:
    return [sum(table[name][number] for number in combo) for name in NUMBER_FEATURES]


def ticket_features(ctx, combo: tuple[int, ...]) -> list[float]:
    sorted_combo = sorted(combo)
    gaps = [right - left for left, right in zip(sorted_combo, sorted_combo[1:])]
    last_draw = set(ctx.prior_draws[-1])
    return [
        float(len({number % TAIL_MOD for number in combo})),
        float(len({(number - 1) // ZONE_SIZE for number in combo})),
        -float(abs(sum(number % 2 for number in combo) - BALANCE_TARGET)),
        -float(abs(sum(number <= LOW_HIGH_SPLIT for number in combo) - BALANCE_TARGET)),
        float(sum(abs(a - b) == 1 for a, b in combinations(combo, PAIR_SIZE))),
        -float(max(gaps) - min(gaps)),
        float(len(set(combo).intersection(last_draw))),
    ]


def build_split_data() -> tuple[SplitData, SplitData, SplitData]:
    contexts = chart.load_contexts()
    periods = [build_period_data(ctx) for ctx in contexts]
    discovery_contexts = contexts[:DISCOVERY_PERIODS]
    validation_contexts = contexts[DISCOVERY_PERIODS:]
    discovery = SplitData(periods[:DISCOVERY_PERIODS], chart.null_for_split(discovery_contexts))
    validation = SplitData(periods[DISCOVERY_PERIODS:], chart.null_for_split(validation_contexts))
    full = SplitData(periods, chart.null_for_split(contexts))
    return discovery, validation, full


def choose_overlaps(data: SplitData, position: np.ndarray) -> list[int]:
    number_weights = position[: len(NUMBER_FEATURES)]
    ticket_weights = position[len(NUMBER_FEATURES):]
    overlaps = []
    for period in data.periods:
        scores = period.combo_number_matrix @ number_weights + period.combo_ticket_matrix @ ticket_weights
        overlaps.append(int(period.combo_overlaps[int(np.argmax(scores))]))
    return overlaps


def evaluate_position(data: SplitData, position: np.ndarray) -> Candidate:
    overlaps = choose_overlaps(data, position)
    metrics = chart.metrics_for_overlaps(overlaps, data.nulls)
    objectives = (
        float(metrics["ge4"]),
        float(metrics["avg"]),
        float(metrics["ge5"]),
        -float(metrics["zero"]),
        -float(np.abs(position).sum()),
    )
    return Candidate(position.copy(), metrics, objectives)


def dominates(left: Candidate, right: Candidate) -> bool:
    better_or_equal = all(a >= b for a, b in zip(left.objectives, right.objectives))
    strictly_better = any(a > b for a, b in zip(left.objectives, right.objectives))
    return better_or_equal and strictly_better


def better_for_personal(current: Candidate, previous: Candidate) -> Candidate:
    if dominates(current, previous):
        return current
    if dominates(previous, current):
        return previous
    return current if scalar_score(current) > scalar_score(previous) else previous


def scalar_score(candidate: Candidate) -> float:
    metrics = candidate.metrics
    return (
        metrics["ge4"] * 10.0
        + metrics["avg"] * 2.0
        + metrics["ge5"] * 1.5
        - metrics["zero"] * 0.25
        - float(np.abs(candidate.position).sum()) * 0.02
    )


def update_archive(archive: list[Candidate], candidate: Candidate) -> list[Candidate]:
    if any(dominates(existing, candidate) for existing in archive):
        return archive
    kept = [existing for existing in archive if not dominates(candidate, existing)]
    if any(np.allclose(existing.position, candidate.position) for existing in kept):
        return kept
    kept.append(candidate)
    kept.sort(key=lambda item: (-scalar_score(item), -item.metrics["ge4"], -item.metrics["avg"]))
    return kept[:ARCHIVE_LIMIT]


def seed_positions(rng: np.random.Generator) -> np.ndarray:
    positions = rng.uniform(-0.7, 0.7, size=(PARTICLE_COUNT, len(ALL_FEATURES)))
    seeds = known_seeds()
    for idx, seed in enumerate(seeds[:PARTICLE_COUNT]):
        positions[idx] = seed
    return positions


def known_seeds() -> list[np.ndarray]:
    specs = [
        {"count_z": 1, "score_z": 1, "run_body3_z": -1, "rank_line8_z": 1},
        {"count_z": 1, "run_body3_z": -2},
        {"score_z": 1, "run_endpoint1_z": 1, "adjacency_count": 1},
        {"count_z": 1, "score_z": 1, "rank_line8_z": 1},
        {"count_z": 1, "score_z": 1, "hot21_z": -1, "gap_z": 1},
        {"count_z": 1, "score_z": 1, "tail_diversity": 1, "run_body3_z": -1},
    ]
    return [vector_from_spec(spec) for spec in specs]


def vector_from_spec(spec: dict[str, float]) -> np.ndarray:
    vector = np.zeros(len(ALL_FEATURES), dtype=float)
    feature_index = {name: idx for idx, name in enumerate(ALL_FEATURES)}
    for name, weight in spec.items():
        vector[feature_index[name]] = weight
    return vector


def optimize_pso(discovery: SplitData) -> dict:
    rng = np.random.default_rng(RNG_SEED)
    positions = seed_positions(rng)
    state = SwarmState(positions, rng.uniform(-0.1, 0.1, size=positions.shape))
    personal = [evaluate_position(discovery, position) for position in state.positions]
    archive: list[Candidate] = []
    for candidate in personal:
        archive = update_archive(archive, candidate)
    trace = []
    for iteration in range(ITERATIONS):
        leader = choose_leader(archive, rng)
        step = MoveStep(leader, rng.random(size=state.positions.shape), rng.random(size=state.positions.shape))
        state = move_particles(state, personal, step)
        for idx, position in enumerate(state.positions):
            candidate = evaluate_position(discovery, position)
            personal[idx] = better_for_personal(candidate, personal[idx])
            archive = update_archive(archive, candidate)
        trace.append(trace_row(iteration, archive))
    return {"archive": archive, "trace": trace}


def choose_leader(archive: list[Candidate], rng: np.random.Generator) -> Candidate:
    top = sorted(archive, key=scalar_score, reverse=True)[: min(len(archive), 8)]
    return top[int(rng.integers(0, len(top)))]


def move_particles(state: SwarmState, personal: list[Candidate], step: MoveStep) -> SwarmState:
    personal_positions = np.array([candidate.position for candidate in personal])
    new_velocities = (
        INERTIA * state.velocities
        + COGNITIVE * step.r1 * (personal_positions - state.positions)
        + SOCIAL * step.r2 * (step.leader.position - state.positions)
    )
    new_velocities = np.clip(new_velocities, -VELOCITY_LIMIT, VELOCITY_LIMIT)
    new_positions = np.clip(state.positions + new_velocities, -POSITION_LIMIT, POSITION_LIMIT)
    return SwarmState(new_positions, new_velocities)


def trace_row(iteration: int, archive: list[Candidate]) -> dict:
    best = max(archive, key=scalar_score)
    return {
        "iteration": iteration + 1,
        "archive_size": len(archive),
        "best_ge4": best.metrics["ge4"],
        "best_avg": best.metrics["avg"],
        "best_ge5": best.metrics["ge5"],
        "best_scalar": round(scalar_score(best), 4),
    }


def evaluate_archive(data: SplitData, archive: list[Candidate], split: str) -> list[dict]:
    rows = []
    for idx, candidate in enumerate(archive):
        evaluated = evaluate_position(data, candidate.position)
        row = {"id": idx, "split": split, "weights": weight_map(candidate.position)}
        row.update(evaluated.metrics)
        row["scalar"] = round(scalar_score(evaluated), 4)
        rows.append(row)
    rows.sort(key=lambda row: (-row["ge4"], row["p_ge4"], -row["avg"], -row["ge5"]))
    return rows


def weight_map(position: np.ndarray) -> dict[str, float]:
    return {
        name: round(float(weight), 4)
        for name, weight in zip(ALL_FEATURES, position)
        if abs(weight) >= 0.05
    }


def build_payload() -> dict:
    discovery, validation, full = build_split_data()
    result = optimize_pso(discovery)
    archive = merge_seed_candidates(discovery, result["archive"])
    validation_rows = evaluate_archive(validation, archive, "validation")
    discovery_rows = evaluate_archive(discovery, archive, "discovery")
    full_rows = evaluate_archive(full, archive, "full_descriptive")
    best = validation_rows[0]
    return {
        "meta": {
            "particles": PARTICLE_COUNT,
            "iterations": ITERATIONS,
            "archive_size": len(archive),
            "seed_count": len(known_seeds()),
            "features": list(ALL_FEATURES),
            "objectives": ["ge4", "avg", "ge5", "-zero", "-l1_weight"],
            "discovery_periods": DISCOVERY_PERIODS,
            "validation_periods": len(validation.periods),
            "best_validation_id": best["id"],
            "best_validation_ge4": best["ge4"],
            "best_validation_p_ge4": best["p_ge4"],
            "warning": "PSO is optimized on discovery only; validation rows are the claim gate.",
        },
        "trace": result["trace"],
        "validation_archive": validation_rows[:REPORT_ROWS],
        "discovery_archive": discovery_rows[:REPORT_ROWS],
        "full_descriptive_archive": full_rows[:REPORT_ROWS],
    }


def merge_seed_candidates(discovery: SplitData, archive: list[Candidate]) -> list[Candidate]:
    merged = list(archive)
    for position in known_seeds():
        candidate = evaluate_position(discovery, position)
        if not any(np.allclose(candidate.position, existing.position) for existing in merged):
            merged.append(candidate)
    return merged


def build_summary(payload: dict) -> str:
    meta = payload["meta"]
    best = payload["validation_archive"][0]
    lines = [
        "# Stage131 — Multi-Objective PSO Pool Selector",
        "",
        f"Particles={meta['particles']}, iterations={meta['iterations']}, archive={meta['archive_size']}.",
        f"Objectives: {', '.join(meta['objectives'])}.",
        "",
        "## Validation Verdict",
        "",
        (
            f"Best validation id={best['id']}: ge4={best['ge4']}, ge5={best['ge5']}, "
            f"avg={best['avg']}, z={best['z_ge4']}, p={best['p_ge4']:.6f}."
        ),
        "",
        "## Validation Pareto Candidates",
        "",
        "| id | ge4 | ge5 | avg | zero | z | p | top weights |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["validation_archive"][:12]:
        lines.append(format_candidate(row))
    lines.extend(["", "## PSO Trace Tail", "", "```json"])
    lines.append(json.dumps(payload["trace"][-8:], ensure_ascii=False, indent=2))
    lines.extend(["```", "", "Full JSON includes discovery and full descriptive archive rows."])
    return "\n".join(lines) + "\n"


def format_candidate(row: dict) -> str:
    top_weights = sorted(row["weights"].items(), key=lambda item: -abs(item[1]))[:5]
    summary = ", ".join(f"{name}:{weight:+.2f}" for name, weight in top_weights)
    return (
        f"| {row['id']} | {row['ge4']} | {row['ge5']} | {row['avg']:.3f} | "
        f"{row['zero']} | {row['z_ge4']:.2f} | {row['p_ge4']:.6f} | {summary} |"
    )


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    best = payload["validation_archive"][0]
    print(
        f"best_validation_id={best['id']} ge4={best['ge4']} ge5={best['ge5']} "
        f"avg={best['avg']} p={best['p_ge4']}"
    )
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
