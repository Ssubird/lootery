"""Random-null audit and shrinkage-weighted source aggregation for Keno8."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.config import load_config
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.evaluation.run_guard import assert_not_falsified
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.source_set import build_source_set

UNIVERSE = tuple(range(1, 81))
CORE_SOURCES = ("mingpan_line", "data_line", "fusion_line", "residual_attention_reference")
AUDIT_CANDIDATES = (*CORE_SOURCES, "equal_blend")
POOL_SIZE = 12
DRAW_SIZE = 20
RANDOM_EXPECTED = POOL_SIZE * DRAW_SIZE / len(UNIVERSE)
HYPERGEOMETRIC_VARIANCE = POOL_SIZE * 0.25 * 0.75 * (80 - POOL_SIZE) / 79
AUDIT_WINDOWS = (40, 120, 300, 600)
LOOKBACKS = (60, 120, 300)
PRIOR_STRENGTHS = (24.0, 48.0, 96.0)
Z_FLOORS = (0.0, 0.5)
HOLDOUT = 120
BOOTSTRAPS = 5_000
BLOCK_SIZE = 8
SEED = 20260712


@dataclass(frozen=True)
class SourceRow:
    period: str
    sources: Mapping[str, tuple[int, ...]]
    actual: frozenset[int]


@dataclass(frozen=True)
class ShrinkConfig:
    lookback: int
    prior_strength: float
    z_floor: float


def run(output_path: Path) -> dict[str, object]:
    assert_not_falsified(
        "dynamic_source_weighting",
        context="randomness_aware_source_audit.run",
    )
    source_set = build_source_set(load_config())
    rows = complete_rows(source_set.historical)
    audits = [audit_window(rows[-window:], window) for window in AUDIT_WINDOWS]
    variants = [evaluate_shrinkage(rows, config) for config in configs()]
    winner = max(variants, key=development_key)
    current_weights = shrinkage_weights(rows, config_from_row(winner))
    current_row = current_source_row(source_set.current)
    paired = paired_comparisons(rows[-HOLDOUT:], winner["rows"][-HOLDOUT:])
    rolling = rolling_origin(variants)
    payload = {
        "experiment": "randomness_aware_source_audit",
        "null": {
            "distribution": "Hypergeometric(N=80,K=20,n=12)",
            "expected_hits": RANDOM_EXPECTED,
            "variance": round(HYPERGEOMETRIC_VARIANCE, 6),
        },
        "scope": {"periods": len(rows), "first": rows[0].period, "last": rows[-1].period},
        "audits": audits,
        "selection": {
            "method": "development selective value; final 120 periods held out",
            "config": config_view(winner),
            "development": winner["development"],
            "held_out": winner["held_out"],
            "baselines": baseline_comparison(rows[-HOLDOUT:]),
            "paired": paired,
            "rolling_origin": rolling,
        },
        "current": {
            "weights": {name: round(value, 8) for name, value in current_weights.items()},
            "decision": "active" if sum(current_weights.values()) > 0 else "abstain",
            "reason": "positive random-adjusted posterior evidence required",
            "target_period": current_row.period,
            "shrink_pool12": list(weighted_ticket(current_row, current_weights)) if sum(current_weights.values()) > 0 else [],
            "equal_pool12": list(weighted_ticket(current_row, {name: 0.25 for name in CORE_SOURCES})),
        },
        "verdict": verdict(winner, paired),
    }
    write_json(output_path, payload)
    return payload


def complete_rows(sources: Sequence[NumberSource]) -> list[SourceRow]:
    grouped: dict[str, dict[str, NumberSource]] = {}
    for source in sources:
        if source.name in CORE_SOURCES and source.actual_numbers:
            grouped.setdefault(source.period, {})[source.name] = source
    rows = []
    for period in sorted(grouped, key=int):
        by_name = grouped[period]
        if not set(CORE_SOURCES).issubset(by_name):
            continue
        actuals = {by_name[name].actual_numbers for name in CORE_SOURCES}
        if len(actuals) != 1:
            raise ValueError(f"source actual mismatch at {period}")
        rows.append(SourceRow(period, {name: by_name[name].top(POOL_SIZE) for name in CORE_SOURCES}, next(iter(actuals))))
    if len(rows) < max(AUDIT_WINDOWS) + HOLDOUT:
        raise ValueError(f"need at least {max(AUDIT_WINDOWS) + HOLDOUT} complete source periods, got {len(rows)}")
    return rows


def current_source_row(sources: Sequence[NumberSource]) -> SourceRow:
    by_name = {source.name: source for source in sources if source.name in CORE_SOURCES}
    missing = set(CORE_SOURCES) - set(by_name)
    if missing:
        raise ValueError(f"current source audit missing: {sorted(missing)}")
    periods = {by_name[name].period for name in CORE_SOURCES}
    if len(periods) != 1:
        raise ValueError(f"current source period mismatch: {sorted(periods)}")
    return SourceRow(
        next(iter(periods)),
        {name: by_name[name].top(POOL_SIZE) for name in CORE_SOURCES},
        frozenset(),
    )


def audit_window(rows: Sequence[SourceRow], requested_window: int) -> dict[str, object]:
    source_rows = []
    p_values = {}
    sequences = {}
    for name in AUDIT_CANDIDATES:
        hits = [source_hits(row, name) for row in rows]
        audit = hit_audit(hits)
        source_rows.append({"name": name, **audit})
        p_values[name] = float(audit["p_one_sided"])
        sequences[name] = [value - RANDOM_EXPECTED for value in hits]
    q_values = benjamini_hochberg(p_values)
    for row in source_rows:
        row["q_fdr"] = q_values[str(row["name"])]
    return {
        "window": requested_window,
        "n": len(rows),
        "sources": sorted(source_rows, key=lambda row: float(row["mean_excess"]), reverse=True),
        "reality_check": reality_check(sequences),
    }


def hit_audit(hits: Sequence[int]) -> dict[str, object]:
    mean_hits = sum(hits) / len(hits)
    standard_error = math.sqrt(HYPERGEOMETRIC_VARIANCE / len(hits))
    z_score = (mean_hits - RANDOM_EXPECTED) / standard_error
    return {
        "avg_hits": round(mean_hits, 6),
        "mean_excess": round(mean_hits - RANDOM_EXPECTED, 6),
        "z": round(z_score, 6),
        "p_one_sided": round(0.5 * math.erfc(z_score / math.sqrt(2.0)), 6),
        "ci95": [round(mean_hits - 1.96 * standard_error, 6), round(mean_hits + 1.96 * standard_error, 6)],
        "ge4": sum(value >= 4 for value in hits),
        "zero": sum(value == 0 for value in hits),
    }


def benjamini_hochberg(p_values: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 1.0
    count = len(ordered)
    for rank, (name, value) in reversed(list(enumerate(ordered, start=1))):
        running = min(running, value * count / rank)
        adjusted[name] = round(min(1.0, running), 6)
    return adjusted


def reality_check(sequences: Mapping[str, Sequence[float]]) -> dict[str, object]:
    length = len(next(iter(sequences.values())))
    observed = max(sum(values) / length for values in sequences.values())
    centered = {name: [value - sum(values) / length for value in values] for name, values in sequences.items()}
    rng = random.Random(SEED + length)
    extreme = 0
    for _ in range(BOOTSTRAPS):
        indices = block_indices(length, rng)
        simulated = max(sum(values[index] for index in indices) / length for values in centered.values())
        extreme += int(simulated >= observed - 1e-12)
    return {
        "best_observed_excess": round(observed, 6),
        "block_size": BLOCK_SIZE,
        "bootstraps": BOOTSTRAPS,
        "p_data_snooping": round((extreme + 1) / (BOOTSTRAPS + 1), 6),
    }


def block_indices(length: int, rng: random.Random) -> list[int]:
    output = []
    while len(output) < length:
        start = rng.randrange(length)
        output.extend((start + offset) % length for offset in range(BLOCK_SIZE))
    return output[:length]


def configs() -> tuple[ShrinkConfig, ...]:
    return tuple(ShrinkConfig(lookback, prior, floor) for lookback in LOOKBACKS for prior in PRIOR_STRENGTHS for floor in Z_FLOORS)


def evaluate_shrinkage(rows: Sequence[SourceRow], config: ShrinkConfig) -> dict[str, object]:
    start = max(config.lookback, len(rows) - 600)
    evaluated = []
    for index in range(start, len(rows)):
        weights = shrinkage_weights(rows[:index], config)
        if sum(weights.values()) <= 0:
            evaluated.append({"period": rows[index].period, "active": False})
            continue
        ticket = weighted_ticket(rows[index], weights)
        evaluated.append({"period": rows[index].period, "active": True, "hits": len(set(ticket) & rows[index].actual)})
    split = max(1, len(evaluated) - HOLDOUT)
    return {
        **config.__dict__,
        "development": selective_summary(evaluated[:split]),
        "held_out": selective_summary(evaluated[split:]),
        "all": selective_summary(evaluated),
        "rows": evaluated,
    }


def shrinkage_weights(rows: Sequence[SourceRow], config: ShrinkConfig) -> dict[str, float]:
    relevant = rows[-config.lookback:]
    weights = {}
    for name in CORE_SOURCES:
        total_hits = sum(source_hits(row, name) for row in relevant)
        trials = len(relevant) * POOL_SIZE
        posterior_rate = (total_hits + 0.25 * config.prior_strength) / (trials + config.prior_strength)
        mean_hits = total_hits / len(relevant)
        z_score = (mean_hits - RANDOM_EXPECTED) / math.sqrt(HYPERGEOMETRIC_VARIANCE / len(relevant))
        weights[name] = max(0.0, posterior_rate - 0.25) * max(0.0, z_score - config.z_floor)
    total = sum(weights.values())
    return {name: value / total if total > 0 else 0.0 for name, value in weights.items()}


def weighted_ticket(row: SourceRow, weights: Mapping[str, float]) -> tuple[int, ...]:
    scores = {number: 0.0 for number in UNIVERSE}
    for name, weight in weights.items():
        for rank, number in enumerate(row.sources[name], start=1):
            scores[number] += weight * (POOL_SIZE - rank + 1)
    return tuple(sorted(scores, key=lambda number: (-scores[number], number))[:POOL_SIZE])


def selective_summary(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    active = [row for row in rows if row.get("active")]
    hits = [int(row["hits"]) for row in active]
    excess = sum(value - RANDOM_EXPECTED for value in hits)
    return {
        "n": len(rows),
        "active_n": len(active),
        "coverage": round(len(active) / len(rows), 6) if rows else 0.0,
        "avg_hits_active": round(sum(hits) / len(hits), 6) if hits else 0.0,
        "avg_excess_active": round(excess / len(hits), 6) if hits else 0.0,
        "selective_value": round(excess / len(rows), 6) if rows else 0.0,
        "ge4_active": sum(value >= 4 for value in hits),
        "zero_active": sum(value == 0 for value in hits),
    }


def baseline_comparison(rows: Sequence[SourceRow]) -> dict[str, object]:
    fusion_hits = [source_hits(row, "fusion_line") for row in rows]
    equal_hits = [len(set(weighted_ticket(row, {name: 0.25 for name in CORE_SOURCES})) & row.actual) for row in rows]
    return {"fusion": hit_audit(fusion_hits), "equal_blend": hit_audit(equal_hits)}


def paired_comparisons(
    rows: Sequence[SourceRow], candidate_rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    by_period = {row.period: row for row in rows}
    candidate = [row for row in candidate_rows if row.get("active")]
    output = {}
    for baseline in ("fusion", "equal_blend"):
        differences = []
        for item in candidate:
            source_row = by_period[str(item["period"])]
            baseline_hits = source_hits(source_row, "fusion_line") if baseline == "fusion" else equal_blend_hits(source_row)
            differences.append(int(item["hits"]) - baseline_hits)
        output[baseline] = paired_sign_test(differences)
    return output


def paired_sign_test(differences: Sequence[int], simulations: int = 20_000) -> dict[str, object]:
    if not differences:
        return {"n": 0, "mean_delta": 0.0, "wins": 0, "ties": 0, "losses": 0, "p_two_sided": 1.0}
    observed = abs(sum(differences) / len(differences))
    rng = random.Random(SEED + len(differences))
    extreme = 0
    for _ in range(simulations):
        randomized = sum(value if rng.random() < 0.5 else -value for value in differences) / len(differences)
        extreme += int(abs(randomized) >= observed - 1e-12)
    return {
        "n": len(differences),
        "mean_delta": round(sum(differences) / len(differences), 6),
        "wins": sum(value > 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        "p_two_sided": round((extreme + 1) / (simulations + 1), 6),
    }


def rolling_origin(variants: Sequence[Mapping[str, object]]) -> dict[str, object]:
    row_count = len(variants[0]["rows"])
    initial = row_count - 4 * HOLDOUT
    blocks = []
    for start in range(initial, row_count, HOLDOUT):
        winner = max(variants, key=lambda row: summary_key(selective_summary(row["rows"][:start])))
        summary = selective_summary(winner["rows"][start:start + HOLDOUT])
        blocks.append({"start": start, "config": config_view(winner), **summary})
    active = sum(int(row["active_n"]) for row in blocks)
    total = sum(int(row["n"]) for row in blocks)
    total_excess = sum(float(row["selective_value"]) * int(row["n"]) for row in blocks)
    return {
        "blocks": blocks,
        "n": total,
        "active_n": active,
        "coverage": round(active / total, 6),
        "selective_value": round(total_excess / total, 6),
        "positive_blocks": sum(float(row["selective_value"]) > 0 for row in blocks),
    }


def summary_key(summary: Mapping[str, object]) -> tuple[float, float, float]:
    return float(summary["selective_value"]), float(summary["coverage"]), float(summary["avg_hits_active"])


def equal_blend_hits(row: SourceRow) -> int:
    ticket = weighted_ticket(row, {name: 0.25 for name in CORE_SOURCES})
    return len(set(ticket) & row.actual)


def development_key(row: Mapping[str, object]) -> tuple[float, float, float]:
    return summary_key(row["development"])


def verdict(winner: Mapping[str, object], paired: Mapping[str, object]) -> dict[str, object]:
    holdout = winner["held_out"]
    equal = paired.get("equal_blend") or {}
    improved = (
        float(holdout["selective_value"]) > 0
        and float(holdout["coverage"]) >= 0.25
        and float(equal.get("mean_delta") or 0) > 0
        and float(equal.get("p_two_sided") or 1) < 0.1
    )
    return {
        "randomness_aware_weighting": "candidate" if improved else "observe",
        "reason": "promotion requires positive held-out value, coverage, and paired superiority over equal blend",
    }


def source_hits(row: SourceRow, name: str) -> int:
    if name == "equal_blend":
        return equal_blend_hits(row)
    return len(set(row.sources[name]) & row.actual)


def config_view(row: Mapping[str, object]) -> dict[str, object]:
    return {key: row[key] for key in ("lookback", "prior_strength", "z_floor")}


def config_from_row(row: Mapping[str, object]) -> ShrinkConfig:
    return ShrinkConfig(int(row["lookback"]), float(row["prior_strength"]), float(row["z_floor"]))
