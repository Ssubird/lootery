"""Stage133: full-fit and oracle forensics for xuan5 6-code fushi hits."""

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
STAGE132_PATH = ROOT / "experiments" / "stage132_fushi6_pso_optimizer" / "run.py"
RESULTS_PATH = DIR / "overfit_fullhit_results.json"
SUMMARY_PATH = DIR / "summary.md"

SET_SIZE = 6
TOP_K_RULES = 16
RNG_SEED = 20260613
RANDOM_SAMPLES = 6000
HILL_STEPS = 2200
POSITION_LIMIT = 5.0
MUTATION_SCALE = 0.35
WEIGHT_REPORT_THRESHOLD = 0.08


@dataclass(frozen=True)
class WeightRule:
    name: str
    weights: np.ndarray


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


def choose_from_position(data, position: np.ndarray) -> list[int]:
    return fushi.choose_indices(data, position)


def metrics_from_indices(data, indices: list[int]) -> dict:
    overlaps = [int(period.combo_overlaps[idx]) for period, idx in zip(data.periods, indices)]
    returns = [fushi.fushi6_return(overlap) for overlap in overlaps]
    metrics = base.chart.metrics_for_overlaps(overlaps, data.nulls)
    stake = len(overlaps) * fushi.STAKE_YUAN
    metrics.update({
        "total_return": sum(returns),
        "net_return": sum(returns) - stake,
        "roi": round(sum(returns) / stake - 1.0, 6),
        "return_ge_stake": sum(value >= fushi.STAKE_YUAN for value in returns),
        "max_return": max(returns),
        "overlap_histogram": {str(i): overlaps.count(i) for i in range(max(overlaps) + 1)},
    })
    return metrics


def oracle_indices(data) -> list[int]:
    indices = []
    for period in data.periods:
        indices.append(int(np.argmax(period.combo_overlaps)))
    return indices


def leakage_indices(data) -> list[int]:
    return oracle_indices(data)


def evaluate_weight_rule(data, rule: WeightRule) -> dict:
    indices = choose_from_position(data, rule.weights)
    row = {"name": rule.name, "weights": weight_map(rule.weights)}
    row.update(metrics_from_indices(data, indices))
    return row


def objective(metrics: dict) -> float:
    return (
        metrics["ge5"] * 1000.0
        + metrics["ge4"] * 50.0
        + metrics["total_return"] * 0.25
        + metrics["avg"] * 8.0
        - metrics["zero"] * 3.0
    )


def random_rule_search(data) -> list[WeightRule]:
    rng = np.random.default_rng(RNG_SEED)
    rules = seeded_rules()
    for idx in range(RANDOM_SAMPLES):
        weights = rng.normal(0.0, 1.0, len(base.ALL_FEATURES))
        weights = np.clip(weights, -POSITION_LIMIT, POSITION_LIMIT)
        rules.append(WeightRule(f"random_fullfit_{idx}", weights))
    best = top_rules(data, rules, TOP_K_RULES)
    return hill_climb_rules(data, best, rng)


def seeded_rules() -> list[WeightRule]:
    rules = []
    for idx, position in enumerate(fushi.known_seed_positions()):
        rules.append(WeightRule(f"seed_{idx}", position))
    return rules


def top_rules(data, rules: list[WeightRule], limit: int) -> list[WeightRule]:
    scored = []
    for rule in rules:
        metrics = evaluate_weight_rule(data, rule)
        scored.append((objective(metrics), rule))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [rule for _score, rule in scored[:limit]]


def hill_climb_rules(data, seeds: list[WeightRule], rng: np.random.Generator) -> list[WeightRule]:
    improved = []
    for seed in seeds:
        current = seed
        current_score = objective(evaluate_weight_rule(data, current))
        for _step in range(HILL_STEPS):
            candidate = mutate_rule(current, rng)
            candidate_score = objective(evaluate_weight_rule(data, candidate))
            if candidate_score >= current_score:
                current = candidate
                current_score = candidate_score
        improved.append(current)
    return top_rules(data, improved + seeds, TOP_K_RULES)


def mutate_rule(rule: WeightRule, rng: np.random.Generator) -> WeightRule:
    weights = rule.weights.copy()
    index = int(rng.integers(0, len(weights)))
    weights[index] += float(rng.normal(0.0, MUTATION_SCALE))
    weights = np.clip(weights, -POSITION_LIMIT, POSITION_LIMIT)
    return WeightRule(f"{rule.name.split('_hc')[0]}_hc", weights)


def oracle_report(data) -> dict:
    oracle = metrics_from_indices(data, oracle_indices(data))
    leakage = metrics_from_indices(data, leakage_indices(data))
    return {
        "pool_oracle_best_possible": oracle,
        "label_leakage_exact_same_as_oracle": leakage,
        "explanation": (
            "Pool oracle chooses the best 6-code combo after seeing the draw. "
            "No non-leaking rule can exceed it; exact full-hit requires target leakage "
            "or a period-to-winning-combo lookup table."
        ),
    }


def feature_need_report(best_rows: list[dict]) -> list[dict]:
    aggregate: dict[str, list[float]] = {}
    for row in best_rows:
        for name, value in row["weights"].items():
            aggregate.setdefault(name, []).append(value)
    rows = []
    for name, values in aggregate.items():
        rows.append({
            "feature": name,
            "avg_weight": round(float(np.mean(values)), 4),
            "max_abs_weight": round(max(abs(value) for value in values), 4),
            "positive_count": sum(value > 0 for value in values),
            "negative_count": sum(value < 0 for value in values),
        })
    rows.sort(key=lambda row: -row["max_abs_weight"])
    return rows


def weight_map(weights: np.ndarray) -> dict[str, float]:
    return {
        name: round(float(weight), 4)
        for name, weight in zip(base.ALL_FEATURES, weights)
        if abs(weight) >= WEIGHT_REPORT_THRESHOLD
    }


def build_payload() -> dict:
    _discovery, _validation, full = base.build_split_data()
    rules = random_rule_search(full)
    fullfit_rows = [evaluate_weight_rule(full, rule) for rule in rules]
    fullfit_rows.sort(key=lambda row: (-row["ge5"], -row["ge4"], -row["total_return"], -row["avg"]))
    return {
        "meta": {
            "n_periods": len(full.periods),
            "mode": "full-fit reference only",
            "random_samples": RANDOM_SAMPLES,
            "hill_steps_per_seed": HILL_STEPS,
            "warning": "This is intentionally overfit on all 240 periods; no predictive claim.",
        },
        "oracle": oracle_report(full),
        "best_fullfit_weight_rules": fullfit_rows[:TOP_K_RULES],
        "feature_need_report": feature_need_report(fullfit_rows[:TOP_K_RULES]),
    }


def build_summary(payload: dict) -> str:
    best = payload["best_fullfit_weight_rules"][0]
    oracle = payload["oracle"]["pool_oracle_best_possible"]
    lines = [
        "# Stage133 — Overfit Full-Hit Forensics",
        "",
        payload["meta"]["warning"],
        "",
        "## Theoretical Ceiling",
        "",
        (
            f"Pool oracle: ge4={oracle['ge4']}, ge5={oracle['ge5']}, exact={oracle['exact']}, "
            f"return={oracle['total_return']}, ROI={oracle['roi']:.3f}."
        ),
        "To hit every possible historical ge5, the rule must know which pool numbers were drawn.",
        "",
        "## Best Non-Leaking Full-Fit Weight Rule",
        "",
        (
            f"`{best['name']}`: ge4={best['ge4']}, ge5={best['ge5']}, exact={best['exact']}, "
            f"return={best['total_return']}, ROI={best['roi']:.3f}, avg={best['avg']}."
        ),
        "",
        "## Best Full-Fit Rules",
        "",
        "| rule | ge4 | ge5 | exact | return | ROI | avg | top weights |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["best_fullfit_weight_rules"][:12]:
        lines.append(format_rule(row))
    lines.extend(["", "## Feature Pressure In Top Full-Fit Rules", "", "| feature | avg weight | max abs | + | - |", "|---|---:|---:|---:|---:|"])
    for row in payload["feature_need_report"][:16]:
        lines.append(format_feature(row))
    lines.extend(["", "## Leakage Rule Shape", "", payload["oracle"]["explanation"]])
    return "\n".join(lines) + "\n"


def format_rule(row: dict) -> str:
    top_weights = sorted(row["weights"].items(), key=lambda item: -abs(item[1]))[:5]
    summary = ", ".join(f"{name}:{value:+.2f}" for name, value in top_weights)
    return (
        f"| `{row['name']}` | {row['ge4']} | {row['ge5']} | {row['exact']} | "
        f"{row['total_return']} | {row['roi']:.3f} | {row['avg']:.3f} | {summary} |"
    )


def format_feature(row: dict) -> str:
    return (
        f"| `{row['feature']}` | {row['avg_weight']:+.3f} | {row['max_abs_weight']:.3f} | "
        f"{row['positive_count']} | {row['negative_count']} |"
    )


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    best = payload["best_fullfit_weight_rules"][0]
    oracle = payload["oracle"]["pool_oracle_best_possible"]
    print(
        f"oracle_ge5={oracle['ge5']} best_fullfit_ge5={best['ge5']} "
        f"best_ge4={best['ge4']} return={best['total_return']}"
    )
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
