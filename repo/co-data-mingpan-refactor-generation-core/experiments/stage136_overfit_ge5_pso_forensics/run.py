"""Stage136: overfit ge5 PSO and full-hit oracle forensics."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from report import build_summary

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE134_PATH = ROOT / "experiments" / "stage134_minimal_derived_supplement" / "run.py"
RESULTS_PATH = DIR / "overfit_ge5_pso_results.json"
SUMMARY_PATH = DIR / "summary.md"

SET_SIZE = 6
PARTICLE_COUNT = 80
ITERATIONS = 120
POSITION_LIMIT = 4.0
VELOCITY_LIMIT = 0.75
INERTIA = 0.62
COGNITIVE = 1.35
SOCIAL = 1.35
RNG_SEED = 20260613
TAIL_MOD = 10
ZONE_SIZE = 20
KENO_MAX = 80

FAMILY_NAMES = ("neighbor1", "neighbor2", "mirror", "tail10", "tail20", "bridge", "endpoint")
BASE_FEATURES = (
    "count_z", "score_z", "run_body3_z", "rank_line8_z",
    "run_endpoint1_z", "run_endpoint3_z", "run_bridge1_z", "mirror_rank5_z",
)
STRUCTURAL_FEATURES = ("num_norm", "tail_norm", "zone_norm", "parity")
FEATURE_NAMES = (
    ("pool_flag",)
    + BASE_FEATURES
    + tuple(name for family in FAMILY_NAMES for name in (f"{family}_flag", f"{family}_z"))
    + STRUCTURAL_FEATURES
)


@dataclass(frozen=True)
class PeriodDataset:
    period: str
    candidates: tuple[int, ...]
    feature_matrix: np.ndarray
    hits: np.ndarray
    draw: set[int]
    pool_numbers: set[int]
    family_sets: dict[str, set[int]]
    baseline_overlap: int


@dataclass(frozen=True)
class FeatureInput:
    number: int
    pool_numbers: set[int]
    table: dict
    family_scores: dict
    family_z: dict


@dataclass(frozen=True)
class PsoCandidate:
    position: np.ndarray
    metrics: dict
    objective: float


@dataclass(frozen=True)
class SwarmState:
    positions: np.ndarray
    velocities: np.ndarray


@dataclass(frozen=True)
class MoveInput:
    state: SwarmState
    personal: list[PsoCandidate]
    best: PsoCandidate
    rng: np.random.Generator


@dataclass(frozen=True)
class SwarmEvalInput:
    datasets: list[PeriodDataset]
    state: SwarmState
    personal: list[PsoCandidate]
    best: PsoCandidate


@dataclass(frozen=True)
class OracleRow:
    name: str
    metrics: dict
    avg_size: float
    min_size: int
    max_size: int
    miss_periods: list[dict]


@dataclass(frozen=True)
class RateCounters:
    appearances: Counter[str]
    hits: Counter[str]
    top4_appearances: Counter[str]
    top4_hits: Counter[str]


def load_stage134_module():
    spec = importlib.util.spec_from_file_location("stage134_supplement", STAGE134_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {STAGE134_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


stage134 = load_stage134_module()


def build_datasets(prepared_contexts) -> list[PeriodDataset]:
    datasets = []
    for prepared in prepared_contexts:
        family_scores = family_score_maps(prepared)
        candidates = tuple(sorted(full_candidate_set(prepared, family_scores)))
        family_z = family_z_maps(candidates, family_scores)
        table = stage134.base.merged_feature_table(prepared.ctx)
        matrix = np.array(
            [
                feature_row(FeatureInput(number, prepared.pool_numbers, table, family_scores, family_z))
                for number in candidates
            ],
            dtype=float,
        )
        baseline_overlap = baseline_pool_overlap(prepared)
        datasets.append(
            PeriodDataset(
                period=str(prepared.ctx.record["period"]),
                candidates=candidates,
                feature_matrix=matrix,
                hits=np.array([1 if number in prepared.draw else 0 for number in candidates], dtype=int),
                draw=prepared.draw,
                pool_numbers=prepared.pool_numbers,
                family_sets={name: set(scores) for name, scores in family_scores.items()},
                baseline_overlap=baseline_overlap,
            )
        )
    return datasets


def family_score_maps(prepared) -> dict[str, dict[int, float]]:
    return {name: prepared.cases[(name, 4)].scores for name in FAMILY_NAMES}


def full_candidate_set(prepared, family_scores: dict[str, dict[int, float]]) -> set[int]:
    candidates = set(prepared.pool_numbers)
    for scores in family_scores.values():
        candidates.update(scores)
    return candidates


def family_z_maps(candidates: tuple[int, ...], family_scores: dict[str, dict[int, float]]) -> dict[str, dict[int, float]]:
    z_maps = {}
    for name, scores in family_scores.items():
        values = np.array([scores.get(number, 0.0) for number in candidates], dtype=float)
        std = float(values.std())
        normalized = (values - float(values.mean())) / (std if std else 1.0)
        z_maps[name] = dict(zip(candidates, normalized))
    return z_maps


def feature_row(data: FeatureInput) -> list[float]:
    row = [1.0 if data.number in data.pool_numbers else 0.0]
    row.extend(data.table.get(name, {}).get(data.number, 0.0) for name in BASE_FEATURES)
    for family in FAMILY_NAMES:
        row.append(1.0 if data.number in data.family_scores[family] else 0.0)
        row.append(data.family_z[family][data.number])
    row.extend(structural_features(data.number))
    return row


def structural_features(number: int) -> list[float]:
    return [
        number / KENO_MAX,
        (number % TAIL_MOD) / (TAIL_MOD - 1),
        ((number - 1) // ZONE_SIZE) / ((KENO_MAX // ZONE_SIZE) - 1),
        float(number % 2),
    ]


def baseline_pool_overlap(prepared) -> int:
    scores = prepared.selector_scores["fushi_return"]
    ticket = sorted(scores, key=lambda number: (-scores[number], number))[:SET_SIZE]
    return len(set(ticket).intersection(prepared.draw))


def oracle_rows(prepared_contexts) -> list[OracleRow]:
    return [
        oracle_for_mode(prepared_contexts, "original"),
        oracle_for_mode(prepared_contexts, "top4_union"),
        oracle_for_mode(prepared_contexts, "full_derived_union"),
    ]


def oracle_for_mode(prepared_contexts, mode: str) -> OracleRow:
    overlaps = []
    sizes = []
    miss_periods = []
    for prepared in prepared_contexts:
        candidates = oracle_candidate_set(prepared, mode)
        hit_count = len(candidates.intersection(prepared.draw))
        overlaps.append(min(hit_count, SET_SIZE))
        sizes.append(len(candidates))
        if hit_count < 5:
            miss_periods.append(miss_period(prepared, candidates, hit_count))
    return OracleRow(
        name=mode,
        metrics=metrics_from_overlaps(overlaps),
        avg_size=round(mean(sizes), 4),
        min_size=min(sizes),
        max_size=max(sizes),
        miss_periods=miss_periods,
    )


def oracle_candidate_set(prepared, mode: str) -> set[int]:
    candidates = set(prepared.pool_numbers)
    if mode == "original":
        return candidates
    if mode == "top4_union":
        for family in FAMILY_NAMES:
            candidates.update(stage134.top_supplements(prepared.cases[(family, 4)]))
        return candidates
    if mode == "full_derived_union":
        for family in FAMILY_NAMES:
            candidates.update(prepared.cases[(family, 4)].scores)
        return candidates
    raise ValueError(f"unknown oracle mode: {mode}")


def miss_period(prepared, candidates: set[int], hit_count: int) -> dict:
    return {
        "period": str(prepared.ctx.record["period"]),
        "candidate_hits": hit_count,
        "candidate_size": len(candidates),
        "missing_draw_numbers": sorted(prepared.draw - candidates),
    }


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


def evaluate_position(datasets: list[PeriodDataset], position: np.ndarray) -> PsoCandidate:
    overlaps = choose_overlaps(datasets, position)
    metrics = metrics_from_overlaps(overlaps)
    objective = scalar_objective(metrics, position)
    return PsoCandidate(position.copy(), metrics, objective)


def choose_overlaps(datasets: list[PeriodDataset], position: np.ndarray) -> list[int]:
    overlaps = []
    for dataset in datasets:
        scores = dataset.feature_matrix @ position
        chosen = np.argsort(-scores)[:SET_SIZE]
        overlaps.append(int(dataset.hits[chosen].sum()))
    return overlaps


def scalar_objective(metrics: dict, position: np.ndarray) -> float:
    return (
        metrics["ge5"] * 10000.0
        + metrics["ge4"] * 200.0
        + metrics["total_return"] * 0.1
        + metrics["avg"] * 10.0
        - metrics["zero"]
        - float(np.abs(position).sum()) * 0.05
    )


def optimize(datasets: list[PeriodDataset]) -> dict:
    rng = np.random.default_rng(RNG_SEED)
    positions = seed_positions(rng)
    state = SwarmState(positions, rng.uniform(-0.1, 0.1, size=positions.shape))
    personal = [evaluate_position(datasets, position) for position in state.positions]
    best = max(personal, key=lambda candidate: candidate.objective)
    for _iteration in range(ITERATIONS):
        state = move_particles(MoveInput(state, personal, best, rng))
        personal, best = evaluate_swarm(SwarmEvalInput(datasets, state, personal, best))
    return {"best": best}


def seed_positions(rng: np.random.Generator) -> np.ndarray:
    positions = rng.uniform(-1.0, 1.0, size=(PARTICLE_COUNT, len(FEATURE_NAMES)))
    seeds = known_seed_specs()
    for index, spec in enumerate(seeds[:PARTICLE_COUNT]):
        positions[index] = vector_from_spec(spec)
    return positions


def known_seed_specs() -> list[dict[str, float]]:
    return [
        {"pool_flag": 1.35, "count_z": 1.0, "score_z": 1.0, "run_body3_z": -1.0, "mirror_rank5_z": -1.0},
        {"pool_flag": 1.0, "score_z": 1.0, "bridge_z": 2.0, "endpoint_z": 2.0},
        {"tail10_z": 1.5, "neighbor1_z": 1.5, "pool_flag": 0.5},
        prototype_best_spec(),
    ]


def prototype_best_spec() -> dict[str, float]:
    pairs = (
        ("score_z", 1.5376), ("pool_flag", 1.3559), ("num_norm", -1.0542), ("tail10_z", 0.9408),
        ("mirror_rank5_z", -0.8239), ("rank_line8_z", -0.7741), ("tail10_flag", -0.5908),
        ("bridge_z", 0.5716), ("run_bridge1_z", 0.5472), ("neighbor2_z", -0.5162),
        ("tail20_z", 0.4736), ("zone_norm", 0.4654), ("mirror_flag", -0.4357),
        ("tail_norm", -0.3846), ("tail20_flag", -0.3681),
    )
    return dict(pairs)


def vector_from_spec(spec: dict[str, float]) -> np.ndarray:
    vector = np.zeros(len(FEATURE_NAMES), dtype=float)
    index = {name: idx for idx, name in enumerate(FEATURE_NAMES)}
    for name, value in spec.items():
        vector[index[name]] = value
    return vector


def move_particles(data: MoveInput) -> SwarmState:
    personal_positions = np.array([candidate.position for candidate in data.personal])
    r1 = data.rng.random(size=data.state.positions.shape)
    r2 = data.rng.random(size=data.state.positions.shape)
    velocity = (
        INERTIA * data.state.velocities
        + COGNITIVE * r1 * (personal_positions - data.state.positions)
        + SOCIAL * r2 * (data.best.position - data.state.positions)
    )
    velocity = np.clip(velocity, -VELOCITY_LIMIT, VELOCITY_LIMIT)
    positions = np.clip(data.state.positions + velocity, -POSITION_LIMIT, POSITION_LIMIT)
    return SwarmState(positions, velocity)


def evaluate_swarm(data: SwarmEvalInput) -> tuple[list[PsoCandidate], PsoCandidate]:
    updated = list(data.personal)
    current_best = data.best
    for index, position in enumerate(data.state.positions):
        candidate = evaluate_position(data.datasets, position)
        if candidate.objective > updated[index].objective:
            updated[index] = candidate
        if candidate.objective > current_best.objective:
            current_best = candidate
    return updated, current_best


def pso_diagnostics(datasets: list[PeriodDataset], position: np.ndarray) -> dict:
    selected_counts: Counter[str] = Counter()
    hit_counts: Counter[str] = Counter()
    delta_counts: Counter[str] = Counter()
    for dataset in datasets:
        ticket = select_ticket(dataset, position)
        current_overlap = len(set(ticket).intersection(dataset.draw))
        update_delta_counts(delta_counts, dataset.baseline_overlap, current_overlap)
        update_family_counts((selected_counts, hit_counts), dataset, ticket)
    return {
        "selected_family_counts": dict(sorted(selected_counts.items())),
        "selected_hit_family_counts": dict(sorted(hit_counts.items())),
        "baseline_delta_counts": dict(sorted(delta_counts.items())),
    }


def select_ticket(dataset: PeriodDataset, position: np.ndarray) -> list[int]:
    scores = dataset.feature_matrix @ position
    chosen = np.argsort(-scores)[:SET_SIZE]
    return [dataset.candidates[index] for index in chosen]


def update_family_counts(counters: tuple[Counter[str], Counter[str]], dataset: PeriodDataset, ticket: list[int]) -> None:
    selected, hits = counters
    for number in ticket:
        families = number_families(dataset, number)
        for family in families:
            selected[family] += 1
            if number in dataset.draw:
                hits[family] += 1


def number_families(dataset: PeriodDataset, number: int) -> list[str]:
    families = ["original_pool"] if number in dataset.pool_numbers else []
    families.extend(name for name, numbers in dataset.family_sets.items() if number in numbers)
    return families or ["unclassified"]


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


def fullhit_oracle_forensics(prepared_contexts) -> dict:
    total_hits = 0
    original_hits = 0
    supplement_hits = 0
    supplement_family_counts: Counter[str] = Counter()
    rank_buckets: Counter[str] = Counter()
    for prepared in prepared_contexts:
        update_oracle_for_period(prepared, supplement_family_counts, rank_buckets)
        counts = oracle_period_counts(prepared)
        total_hits += counts["total"]
        original_hits += counts["original"]
        supplement_hits += counts["supplement"]
    return {
        "candidate_hit_counts": {
            "total": total_hits,
            "original_pool": original_hits,
            "supplement_only": supplement_hits,
        },
        "supplement_family_counts": dict(sorted(supplement_family_counts.items())),
        "supplement_best_rank_buckets": dict(sorted(rank_buckets.items())),
        "family_hit_rates": family_hit_rates(prepared_contexts),
    }


def update_oracle_for_period(prepared, family_counts: Counter[str], rank_buckets: Counter[str]) -> None:
    family_scores = family_score_maps(prepared)
    family_ranks = family_rank_maps(family_scores)
    candidates = full_candidate_set(prepared, family_scores)
    for number in prepared.draw.intersection(candidates):
        if number in prepared.pool_numbers:
            continue
        memberships = [family for family, scores in family_scores.items() if number in scores]
        for family in memberships:
            family_counts[family] += 1
        rank_buckets[rank_bucket(best_family_rank(family_ranks, memberships, number))] += 1


def oracle_period_counts(prepared) -> Counter[str]:
    family_scores = family_score_maps(prepared)
    candidates = full_candidate_set(prepared, family_scores)
    counts: Counter[str] = Counter()
    for number in prepared.draw.intersection(candidates):
        counts["total"] += 1
        if number in prepared.pool_numbers:
            counts["original"] += 1
        else:
            counts["supplement"] += 1
    return counts


def family_rank_maps(family_scores: dict[str, dict[int, float]]) -> dict[str, dict[int, int]]:
    return {
        family: {number: rank + 1 for rank, number in enumerate(sorted(scores, key=lambda n: (-scores[n], n)))}
        for family, scores in family_scores.items()
    }


def best_family_rank(family_ranks: dict[str, dict[int, int]], memberships: list[str], number: int) -> int:
    return min(family_ranks[family][number] for family in memberships)


def rank_bucket(rank: int) -> str:
    if rank <= 4:
        return "rank_1_4"
    if rank <= 8:
        return "rank_5_8"
    if rank <= 16:
        return "rank_9_16"
    return "rank_17_plus"


def family_hit_rates(prepared_contexts) -> dict[str, dict]:
    appearances: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    top4_appearances: Counter[str] = Counter()
    top4_hits: Counter[str] = Counter()
    for prepared in prepared_contexts:
        for family in FAMILY_NAMES:
            scores = prepared.cases[(family, 4)].scores
            top4 = set(stage134.top_supplements(prepared.cases[(family, 4)]))
            appearances[family] += len(scores)
            hits[family] += len(set(scores).intersection(prepared.draw))
            top4_appearances[family] += len(top4)
            top4_hits[family] += len(top4.intersection(prepared.draw))
    counters = RateCounters(appearances, hits, top4_appearances, top4_hits)
    return {family: rate_row(counters, family) for family in FAMILY_NAMES}


def rate_row(counters: RateCounters, family: str) -> dict:
    return {
        "all_hits": counters.hits[family],
        "all_appearances": counters.appearances[family],
        "all_hit_rate": round(counters.hits[family] / counters.appearances[family], 6),
        "top4_hits": counters.top4_hits[family],
        "top4_appearances": counters.top4_appearances[family],
        "top4_hit_rate": round(counters.top4_hits[family] / counters.top4_appearances[family], 6),
    }


def top_weights(position: np.ndarray) -> list[dict]:
    weights = [
        {"feature": name, "weight": round(float(weight), 6)}
        for name, weight in zip(FEATURE_NAMES, position)
    ]
    weights.sort(key=lambda row: abs(row["weight"]), reverse=True)
    return weights


def oracle_to_dict(row: OracleRow) -> dict:
    return {
        "name": row.name,
        "metrics": row.metrics,
        "avg_size": row.avg_size,
        "min_size": row.min_size,
        "max_size": row.max_size,
        "miss_periods": row.miss_periods,
    }


def build_payload() -> dict:
    prepared_contexts = stage134.prepare_contexts(stage134.chart.load_contexts())
    datasets = build_datasets(prepared_contexts)
    result = optimize(datasets)
    best = result["best"]
    baseline = metrics_from_overlaps([dataset.baseline_overlap for dataset in datasets])
    return {
        "meta": {
            "n_periods": len(datasets),
            "candidate_rule": "original Stage126 pool plus first-order derived supplement families",
            "pso": {"particles": PARTICLE_COUNT, "iterations": ITERATIONS, "seed": RNG_SEED},
            "feature_names": list(FEATURE_NAMES),
            "family_names": list(FAMILY_NAMES),
        },
        "baseline_fushi_return": baseline,
        "candidate_oracles": [oracle_to_dict(row) for row in oracle_rows(prepared_contexts)],
        "pso_best": {
            "metrics": best.metrics,
            "objective": round(best.objective, 6),
            "top_weights": top_weights(best.position),
            "diagnostics": pso_diagnostics(datasets, best.position),
        },
        "fullhit_oracle_forensics": fullhit_oracle_forensics(prepared_contexts),
    }


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    metrics = payload["pso_best"]["metrics"]
    print(
        f"pso_best ge5={metrics['ge5']} ge4={metrics['ge4']} "
        f"return={metrics['total_return']} roi={metrics['roi']}"
    )
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
