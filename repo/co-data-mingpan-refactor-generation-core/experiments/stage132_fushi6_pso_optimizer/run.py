"""Stage132: PSO optimizer for the concrete xuan5 6-code fushi play."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE131_PATH = ROOT / "experiments" / "stage131_multiobjective_pso" / "run.py"
RESULTS_PATH = DIR / "fushi6_pso_results.json"
SUMMARY_PATH = DIR / "summary.md"

SET_SIZE = 6
STAKE_YUAN = 12
PAYOUT_YUAN = {3: 3, 4: 21, 5: 1000}
PARTICLE_COUNT = 48
ITERATIONS = 90
ARCHIVE_LIMIT = 48
POSITION_LIMIT = 3.0
VELOCITY_LIMIT = 0.75
INERTIA = 0.62
COGNITIVE = 1.35
SOCIAL = 1.35
RNG_SEED = 20260613
REPORT_ROWS = 16


@dataclass(frozen=True)
class Candidate:
    position: np.ndarray
    metrics: dict
    objectives: tuple[float, ...]


@dataclass(frozen=True)
class SwarmState:
    positions: np.ndarray
    velocities: np.ndarray


@dataclass(frozen=True)
class MoveStep:
    leader: Candidate
    r1: np.ndarray
    r2: np.ndarray


def load_stage131_module():
    spec = importlib.util.spec_from_file_location("stage131_pso", STAGE131_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {STAGE131_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load_stage131_module()


def fushi6_return(overlap: int) -> int:
    total = 0
    misses = SET_SIZE - overlap
    for hit_in_ticket, payout in PAYOUT_YUAN.items():
        if hit_in_ticket > overlap:
            continue
        miss_in_ticket = SET_SIZE - 1 - hit_in_ticket
        if miss_in_ticket > misses:
            continue
        total += math.comb(overlap, hit_in_ticket) * math.comb(misses, miss_in_ticket) * payout
    return total


def choose_indices(data, position: np.ndarray) -> list[int]:
    number_count = len(base.NUMBER_FEATURES)
    number_weights = position[:number_count]
    ticket_weights = position[number_count:]
    chosen: list[int] = []
    for period in data.periods:
        scores = period.combo_number_matrix @ number_weights + period.combo_ticket_matrix @ ticket_weights
        chosen.append(int(np.argmax(scores)))
    return chosen


def evaluate_position(data, position: np.ndarray) -> Candidate:
    chosen = choose_indices(data, position)
    overlaps = [int(period.combo_overlaps[idx]) for period, idx in zip(data.periods, chosen)]
    returns = [fushi6_return(overlap) for overlap in overlaps]
    base_metrics = base.chart.metrics_for_overlaps(overlaps, data.nulls)
    total_stake = len(overlaps) * STAKE_YUAN
    total_return = sum(returns)
    metrics = dict(base_metrics)
    metrics.update({
        "total_return": total_return,
        "net_return": total_return - total_stake,
        "roi": round(total_return / total_stake - 1.0, 6),
        "return_ge_stake": sum(value >= STAKE_YUAN for value in returns),
        "max_return": max(returns),
    })
    objectives = (
        float(metrics["total_return"]),
        float(metrics["ge4"]),
        float(metrics["ge5"]),
        float(metrics["avg"]),
        -float(metrics["zero"]),
        -float(np.abs(position).sum()),
    )
    return Candidate(position.copy(), metrics, objectives)


def dominates(left: Candidate, right: Candidate) -> bool:
    better_or_equal = all(a >= b for a, b in zip(left.objectives, right.objectives))
    strictly_better = any(a > b for a, b in zip(left.objectives, right.objectives))
    return better_or_equal and strictly_better


def scalar_score(candidate: Candidate) -> float:
    metrics = candidate.metrics
    return (
        metrics["total_return"] * 0.2
        + metrics["ge4"] * 8.0
        + metrics["avg"] * 2.0
        + metrics["ge5"] * 3.0
        - metrics["zero"] * 0.25
        - float(np.abs(candidate.position).sum()) * 0.02
    )


def better_personal(current: Candidate, previous: Candidate) -> Candidate:
    if dominates(current, previous):
        return current
    if dominates(previous, current):
        return previous
    return current if scalar_score(current) > scalar_score(previous) else previous


def update_archive(archive: list[Candidate], candidate: Candidate) -> list[Candidate]:
    if any(dominates(existing, candidate) for existing in archive):
        return archive
    kept = [existing for existing in archive if not dominates(candidate, existing)]
    if any(np.allclose(existing.position, candidate.position) for existing in kept):
        return kept
    kept.append(candidate)
    kept.sort(key=lambda item: (-scalar_score(item), -item.metrics["total_return"], -item.metrics["ge4"]))
    return kept[:ARCHIVE_LIMIT]


def known_seed_positions() -> list[np.ndarray]:
    seeds = list(base.known_seeds())
    specs = [
        {"count_z": 1, "score_z": 1, "rank_line8_z": 1},
        {"count_z": 1, "score_z": 1, "run_body3_z": -1, "rank_line8_z": 1},
        {"score_z": 1, "run_endpoint1_z": 1, "adjacency_count": 1},
        {"count_z": 1, "score_z": 1, "mirror_rank5_z": -1, "run_body3_z": -1},
    ]
    seeds.extend(base.vector_from_spec(spec) for spec in specs)
    return seeds


def seed_positions(rng: np.random.Generator) -> np.ndarray:
    positions = rng.uniform(-0.7, 0.7, size=(PARTICLE_COUNT, len(base.ALL_FEATURES)))
    for idx, seed in enumerate(known_seed_positions()[:PARTICLE_COUNT]):
        positions[idx] = seed
    return positions


def optimize(discovery) -> dict:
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
            personal[idx] = better_personal(candidate, personal[idx])
            archive = update_archive(archive, candidate)
        trace.append(trace_row(iteration, archive))
    return {"archive": merge_seed_candidates(discovery, archive), "trace": trace}


def choose_leader(archive: list[Candidate], rng: np.random.Generator) -> Candidate:
    top = sorted(archive, key=scalar_score, reverse=True)[: min(len(archive), 10)]
    return top[int(rng.integers(0, len(top)))]


def move_particles(state: SwarmState, personal: list[Candidate], step: MoveStep) -> SwarmState:
    personal_positions = np.array([candidate.position for candidate in personal])
    velocity = (
        INERTIA * state.velocities
        + COGNITIVE * step.r1 * (personal_positions - state.positions)
        + SOCIAL * step.r2 * (step.leader.position - state.positions)
    )
    velocity = np.clip(velocity, -VELOCITY_LIMIT, VELOCITY_LIMIT)
    positions = np.clip(state.positions + velocity, -POSITION_LIMIT, POSITION_LIMIT)
    return SwarmState(positions, velocity)


def merge_seed_candidates(discovery, archive: list[Candidate]) -> list[Candidate]:
    merged = list(archive)
    for position in known_seed_positions():
        candidate = evaluate_position(discovery, position)
        if not any(np.allclose(candidate.position, existing.position) for existing in merged):
            merged.append(candidate)
    return merged


def trace_row(iteration: int, archive: list[Candidate]) -> dict:
    best = max(archive, key=scalar_score)
    return {
        "iteration": iteration + 1,
        "archive_size": len(archive),
        "best_return": best.metrics["total_return"],
        "best_ge4": best.metrics["ge4"],
        "best_ge5": best.metrics["ge5"],
        "best_roi": best.metrics["roi"],
    }


def evaluate_archive(data, archive: list[Candidate], split: str) -> list[dict]:
    rows = []
    for idx, candidate in enumerate(archive):
        evaluated = evaluate_position(data, candidate.position)
        row = {"id": idx, "split": split, "weights": weight_map(candidate.position)}
        row.update(evaluated.metrics)
        row["scalar"] = round(scalar_score(evaluated), 4)
        rows.append(row)
    rows.sort(key=lambda row: (-row["total_return"], -row["ge4"], -row["avg"], row["zero"]))
    return rows


def weight_map(position: np.ndarray) -> dict[str, float]:
    return {
        name: round(float(weight), 4)
        for name, weight in zip(base.ALL_FEATURES, position)
        if abs(weight) >= 0.05
    }


def build_payload() -> dict:
    discovery, validation, full = base.build_split_data()
    result = optimize(discovery)
    archive = result["archive"]
    validation_rows = evaluate_archive(validation, archive, "validation")
    discovery_rows = evaluate_archive(discovery, archive, "discovery")
    full_rows = evaluate_archive(full, archive, "full_descriptive")
    best = validation_rows[0]
    return {
        "meta": {
            "particles": PARTICLE_COUNT,
            "iterations": ITERATIONS,
            "archive_size": len(archive),
            "stake_yuan_per_period": STAKE_YUAN,
            "objectives": ["total_return", "ge4", "ge5", "avg", "-zero", "-l1_weight"],
            "best_validation_id": best["id"],
            "best_validation_return": best["total_return"],
            "best_validation_roi": best["roi"],
            "warning": "optimized on discovery only; validation archive is the claim gate.",
        },
        "trace": result["trace"],
        "validation_archive": validation_rows[:REPORT_ROWS],
        "discovery_archive": discovery_rows[:REPORT_ROWS],
        "full_descriptive_archive": full_rows[:REPORT_ROWS],
    }


def build_summary(payload: dict) -> str:
    meta = payload["meta"]
    best = payload["validation_archive"][0]
    lines = [
        "# Stage132 — Xuan5 6-Code Fushi PSO Optimizer",
        "",
        f"Particles={meta['particles']}, iterations={meta['iterations']}, archive={meta['archive_size']}.",
        f"Stake per period: {meta['stake_yuan_per_period']} yuan.",
        "",
        "## Validation Verdict",
        "",
        (
            f"Best validation id={best['id']}: return={best['total_return']}, "
            f"net={best['net_return']}, ROI={best['roi']:.3f}, ge4={best['ge4']}, "
            f"ge5={best['ge5']}, avg={best['avg']}, p_ge4={best['p_ge4']:.6f}."
        ),
        "",
        "## Validation Pareto Candidates",
        "",
        "| id | return | ROI | ge4 | ge5 | avg | max | weights |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["validation_archive"][:12]:
        lines.append(format_candidate(row))
    lines.extend(["", "## Trace Tail", "", "```json"])
    lines.append(json.dumps(payload["trace"][-8:], ensure_ascii=False, indent=2))
    lines.extend(["```", "", "Full JSON includes discovery and full descriptive archive rows."])
    return "\n".join(lines) + "\n"


def format_candidate(row: dict) -> str:
    top_weights = sorted(row["weights"].items(), key=lambda item: -abs(item[1]))[:5]
    summary = ", ".join(f"{name}:{weight:+.2f}" for name, weight in top_weights)
    return (
        f"| {row['id']} | {row['total_return']} | {row['roi']:.3f} | {row['ge4']} | "
        f"{row['ge5']} | {row['avg']:.3f} | {row['max_return']} | {summary} |"
    )


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    best = payload["validation_archive"][0]
    print(
        f"best_validation_id={best['id']} return={best['total_return']} roi={best['roi']} "
        f"ge4={best['ge4']} ge5={best['ge5']}"
    )
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
