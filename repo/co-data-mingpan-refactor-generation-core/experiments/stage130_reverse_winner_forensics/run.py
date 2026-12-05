"""Stage130: reverse forensic mining of winning-number traits inside Stage126 pools.

This stage is intentionally allowed to full-fit as a hypothesis generator. It
does not claim production validity; it searches for traits that describe actual
hit numbers inside the already-built main-arch pool.
"""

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

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE129_PATH = ROOT / "experiments" / "stage129_chartline_rule_search" / "run.py"
RESULTS_PATH = DIR / "reverse_forensics_results.json"
SUMMARY_PATH = DIR / "summary.md"

SET_SIZE = 6
MID3_THRESHOLD = 3
MID4_THRESHOLD = 4
MID5_THRESHOLD = 5
TOP_REPORT_ROWS = 20
TOP_FEATURES_FOR_PAIR_SEARCH = 14
OVERFIT_RULE_REPORT_ROWS = 25
TAIL_MOD = 10
RECENT_FAST_WINDOW = 8
RECENT_LONG_WINDOW = 21
DIRECTION_SIGNS = (-1.0, 1.0)
ANCHOR_WEIGHTS = (("count_z", 1.0), ("score_z", 1.0))
ANCHOR_FEATURE_NAMES = frozenset(name for name, _weight in ANCHOR_WEIGHTS)
PAIR_SIZE = 2


@dataclass(frozen=True)
class RuleSpec:
    name: str
    weights: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class EvalBundle:
    contexts: list
    tables: list[dict[str, dict[int, float]]]
    nulls: dict


@dataclass(frozen=True)
class TailCondition:
    threshold: float
    high: bool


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


def binary_seen(ctx, window: int) -> dict[int, float]:
    recent = set().union(*(set(draw) for draw in ctx.prior_draws[-window:]))
    return {number: float(number in recent) for number in chart.pool(ctx)}


def tail_pressure(ctx, window: int) -> dict[int, float]:
    counts: Counter[int] = Counter()
    for draw in ctx.prior_draws[-window:]:
        counts.update(number % TAIL_MOD for number in draw)
    return {number: float(counts[number % TAIL_MOD]) for number in chart.pool(ctx)}


def extra_feature_table(ctx) -> dict[str, dict[int, float]]:
    gaps = chart.gap_since_seen(ctx)
    fast_counts = history_counts(ctx, RECENT_FAST_WINDOW)
    long_counts = history_counts(ctx, RECENT_LONG_WINDOW)
    return {
        "repeat1": binary_seen(ctx, 1),
        "repeat2": binary_seen(ctx, 2),
        "hot8_z": chart.z_normalize({n: float(fast_counts[n]) for n in chart.pool(ctx)}),
        "hot21_z": chart.z_normalize({n: float(long_counts[n]) for n in chart.pool(ctx)}),
        "gap_z": chart.z_normalize({n: float(gaps[n]) for n in chart.pool(ctx)}),
        "tail_hot8_z": chart.z_normalize(tail_pressure(ctx, RECENT_FAST_WINDOW)),
        "tail_hot21_z": chart.z_normalize(tail_pressure(ctx, RECENT_LONG_WINDOW)),
    }


def merged_feature_table(ctx) -> dict[str, dict[int, float]]:
    table = chart.feature_table(ctx)
    table.update(extra_feature_table(ctx))
    return table


def build_bundle() -> EvalBundle:
    contexts = chart.load_contexts()
    tables = [merged_feature_table(ctx) for ctx in contexts]
    nulls = chart.null_for_split(contexts)
    return EvalBundle(contexts=contexts, tables=tables, nulls=nulls)


def flatten_observations(bundle: EvalBundle) -> list[dict]:
    rows = []
    for ctx, table in zip(bundle.contexts, bundle.tables):
        hits = chart.draw_set(ctx)
        for number in chart.pool(ctx):
            rows.append({
                "period": ctx.record["period"],
                "number": number,
                "hit": number in hits,
                "features": {name: values[number] for name, values in table.items()},
            })
    return rows


def feature_forensics(observations: list[dict]) -> list[dict]:
    feature_names = sorted(observations[0]["features"])
    rows = []
    for name in feature_names:
        rows.append(feature_summary(observations, name))
    rows.sort(key=lambda row: (-abs(row["best_lift"]), row["name"]))
    return rows


def feature_summary(observations: list[dict], name: str) -> dict:
    values = [row["features"][name] for row in observations]
    hits = [row["hit"] for row in observations]
    overall = sum(hits) / len(hits)
    hit_values = [value for value, hit in zip(values, hits) if hit]
    miss_values = [value for value, hit in zip(values, hits) if not hit]
    low_threshold, high_threshold = quantiles(values)
    high_rate = conditional_rate(values, hits, TailCondition(high_threshold, True))
    low_rate = conditional_rate(values, hits, TailCondition(low_threshold, False))
    high_lift = high_rate - overall
    low_lift = low_rate - overall
    direction = "high" if high_lift >= low_lift else "low"
    best_rate = high_rate if direction == "high" else low_rate
    return {
        "name": name,
        "direction": direction,
        "overall_hit_rate": round(overall, 6),
        "hit_mean": round(mean(hit_values), 6),
        "miss_mean": round(mean(miss_values), 6),
        "mean_delta_hit_minus_miss": round(mean(hit_values) - mean(miss_values), 6),
        "best_tail_hit_rate": round(best_rate, 6),
        "best_lift": round(max(high_lift, low_lift), 6),
        "low_tail_hit_rate": round(low_rate, 6),
        "high_tail_hit_rate": round(high_rate, 6),
    }


def quantiles(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    low = ordered[len(ordered) // 4]
    high = ordered[(len(ordered) * 3) // 4]
    return low, high


def conditional_rate(values: list[float], hits: list[bool], condition: TailCondition) -> float:
    selected = [hit for value, hit in zip(values, hits) if value >= condition.threshold] if condition.high else [
        hit for value, hit in zip(values, hits) if value <= condition.threshold
    ]
    if not selected:
        raise ValueError("empty tail selection")
    return sum(selected) / len(selected)


def build_rules(feature_rows: list[dict]) -> list[RuleSpec]:
    candidates = [row["name"] for row in feature_rows if row["name"] not in ANCHOR_FEATURE_NAMES]
    candidates = candidates[:TOP_FEATURES_FOR_PAIR_SEARCH]
    rules = base_rules(candidates)
    for left, right in combinations(candidates, PAIR_SIZE):
        for left_sign in DIRECTION_SIGNS:
            for right_sign in DIRECTION_SIGNS:
                weights = ANCHOR_WEIGHTS + ((left, left_sign), (right, right_sign))
                rules.append(RuleSpec(name=rule_name(weights), weights=weights))
    return dedupe_rules(rules)


def base_rules(candidates: list[str]) -> list[RuleSpec]:
    rules = [RuleSpec(name="anchor:count+score", weights=ANCHOR_WEIGHTS)]
    for name in candidates:
        for sign in DIRECTION_SIGNS:
            weights = ANCHOR_WEIGHTS + ((name, sign),)
            rules.append(RuleSpec(name=rule_name(weights), weights=weights))
    return rules


def rule_name(weights: tuple[tuple[str, float], ...]) -> str:
    return "fullfit:" + "+".join(f"{name}{weight:+g}" for name, weight in weights)


def dedupe_rules(rules: list[RuleSpec]) -> list[RuleSpec]:
    seen: set[str] = set()
    unique = []
    for rule in rules:
        if rule.name in seen:
            continue
        seen.add(rule.name)
        unique.append(rule)
    return unique


def choose_numbers(ctx, table: dict[str, dict[int, float]], rule: RuleSpec) -> list[int]:
    scores = {}
    for number in chart.pool(ctx):
        scores[number] = sum(table[name][number] * weight for name, weight in rule.weights)
    return sorted(chart.pool(ctx), key=lambda number: (-scores[number], number))[:SET_SIZE]


def overlaps_for_rule(bundle: EvalBundle, rule: RuleSpec) -> list[int]:
    overlaps = []
    for ctx, table in zip(bundle.contexts, bundle.tables):
        chosen = choose_numbers(ctx, table, rule)
        overlaps.append(len(set(chosen).intersection(chart.draw_set(ctx))))
    return overlaps


def evaluate_rule(bundle: EvalBundle, rule: RuleSpec) -> dict:
    overlaps = overlaps_for_rule(bundle, rule)
    metrics = chart.metrics_for_overlaps(overlaps, bundle.nulls)
    row = {"name": rule.name, "weights": list(rule.weights), "mode": "fullfit_reference_only"}
    row.update(metrics)
    return row


def fullfit_search(bundle: EvalBundle, rules: list[RuleSpec]) -> list[dict]:
    rows = [evaluate_rule(bundle, rule) for rule in rules]
    rows.sort(key=lambda row: (-row["ge4"], row["p_ge4"], -row["avg"], row["name"]))
    return rows


def oracle_pool_stats(bundle: EvalBundle) -> dict:
    hit_counts = [len(set(chart.pool(ctx)).intersection(chart.draw_set(ctx))) for ctx in bundle.contexts]
    return {
        "avg_pool_hits": round(mean(hit_counts), 4),
        "ge3": sum(count >= MID3_THRESHOLD for count in hit_counts),
        "ge4": sum(count >= MID4_THRESHOLD for count in hit_counts),
        "ge5": sum(count >= MID5_THRESHOLD for count in hit_counts),
        "histogram": {str(i): hit_counts.count(i) for i in range(max(hit_counts) + 1)},
    }


def build_payload(bundle: EvalBundle) -> dict:
    observations = flatten_observations(bundle)
    feature_rows = feature_forensics(observations)
    rules = build_rules(feature_rows)
    fullfit_rows = fullfit_search(bundle, rules)
    best = fullfit_rows[0]
    return {
        "meta": {
            "n_periods": len(bundle.contexts),
            "number_observations": len(observations),
            "features_analyzed": len(feature_rows),
            "fullfit_rules": len(rules),
            "best_fullfit_rule": best["name"],
            "best_fullfit_p_ge4": best["p_ge4"],
            "warning": "fullfit rows are reverse-forensic inspiration only; no validation claim.",
            "baseline": "exact pool-random null from Stage129",
        },
        "oracle_pool_upper_bound": oracle_pool_stats(bundle),
        "feature_forensics": feature_rows,
        "fullfit_rules": fullfit_rows[:OVERFIT_RULE_REPORT_ROWS],
    }


def build_summary(payload: dict) -> str:
    meta = payload["meta"]
    best = payload["fullfit_rules"][0]
    lines = [
        "# Stage130 — Reverse Winner Forensics",
        "",
        "This stage intentionally allows full-fit reverse mining as a rule idea generator.",
        f"Observations: {meta['number_observations']} pool-number rows, features: {meta['features_analyzed']}, rules: {meta['fullfit_rules']}.",
        "",
        "## Full-Fit Warning",
        "",
        meta["warning"],
        "",
        "## Best Full-Fit Reference Rule",
        "",
        (
            f"`{best['name']}`: ge4={best['ge4']}, ge5={best['ge5']}, avg={best['avg']}, "
            f"z={best['z_ge4']}, p={best['p_ge4']:.6f}."
        ),
        "",
        "## Winning-Number Trait Lifts",
        "",
        "| feature | direction | hit mean | miss mean | tail hit rate | lift |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in payload["feature_forensics"][:TOP_REPORT_ROWS]:
        lines.append(format_feature(row))
    lines.extend(["", "## Full-Fit Top Rules", "", "| rule | ge4 | ge5 | avg | z | p |", "|---|---:|---:|---:|---:|---:|"])
    for row in payload["fullfit_rules"][:TOP_REPORT_ROWS]:
        lines.append(format_rule(row))
    lines.extend(["", "## Pool Oracle Upper Bound", "", json.dumps(payload["oracle_pool_upper_bound"], ensure_ascii=False, indent=2)])
    return "\n".join(lines) + "\n"


def format_feature(row: dict) -> str:
    return (
        f"| `{row['name']}` | {row['direction']} | {row['hit_mean']:.3f} | "
        f"{row['miss_mean']:.3f} | {row['best_tail_hit_rate']:.3f} | {row['best_lift']:.3f} |"
    )


def format_rule(row: dict) -> str:
    return f"| `{row['name']}` | {row['ge4']} | {row['ge5']} | {row['avg']:.3f} | {row['z_ge4']:.2f} | {row['p_ge4']:.6f} |"


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    bundle = build_bundle()
    payload = build_payload(bundle)
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
    best = payload["fullfit_rules"][0]
    print(
        f"features={payload['meta']['features_analyzed']} rules={payload['meta']['fullfit_rules']} "
        f"best={best['name']} ge4={best['ge4']} z={best['z_ge4']} p={best['p_ge4']}"
    )
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
