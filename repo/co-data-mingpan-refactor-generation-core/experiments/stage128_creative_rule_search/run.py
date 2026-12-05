"""Stage128: creative rule-grammar search inside the Stage126 main-arch pool.

This is deliberately exploratory, but not allowed to silently promote in-sample
luck. A finite rule grammar is searched on the first half of the OOS records and
only the discovered finalists are scored on the second half.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Callable

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "experiments" / "stage126_mainarch_fushi6" / "dataset.json"
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
RESULTS_PATH = DIR / "creative_search_results.json"
SUMMARY_PATH = DIR / "summary.md"

KENO_MAX_NUMBER = 80
MIRROR_SUM = KENO_MAX_NUMBER + 1
SET_SIZE = 6
PAIR_SIZE = 2
MID3_THRESHOLD = 3
MID4_THRESHOLD = 4
MID5_THRESHOLD = 5
DISCOVERY_PERIODS = 120
FINALIST_COUNT = 12
FAMILY_WISE_ALPHA = 0.05
REPORT_ROWS = 15
LOW_HIGH_SPLIT = 40
TAIL_MOD = 10
ZONE_SIZE = 20
BALANCE_TARGET = SET_SIZE // 2
ADJACENT_DISTANCE = 1
CLUSTER_DISTANCE = 2
RECENT_SHORT_WINDOW = 3
RECENT_FAST_WINDOW = 8
RECENT_LONG_WINDOW = 21
GAP_WAVE_SHORT = 7
GAP_WAVE_LONG = 13
PERIOD_PHASE_MODS = (5, 7)
PHASE5_MODULUS = 5
REPEAT_TARGETS = (1, 2, 3)
WEIGHT_VALUES = (-2.0, -1.0, 1.0, 2.0)

ANCHOR_FEATURES = ("score_z", "count_z")
CREATIVE_FEATURES = (
    "repeat1",
    "repeat2",
    "hot8_z",
    "hot21_z",
    "gap_z",
    "gap_wave7_z",
    "gap_wave13_z",
    "tail8_z",
    "tail21_z",
    "zone8_z",
    "mirror3",
    "neighbor3_z",
    "cluster_z",
    "phase5",
    "phase7",
)
BASELINE_FEATURES = ("score_z", "count_z", "repeat1", "gap_z")
TICKET_FEATURES = (
    "repeat1_count",
    "tail_diversity",
    "zone_coverage",
    "parity_balance",
    "low_high_balance",
    "adjacency_count",
    "mirror_pairs",
    "phase5_count",
)
REPEAT_TARGET_PREFIX = "repeat_target_"


@dataclass(frozen=True)
class PeriodContext:
    record: dict
    prior_draws: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class RuleSpec:
    name: str
    family: str
    kind: str
    number_weights: tuple[tuple[str, float], ...]
    ticket_weights: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class SplitResult:
    split: str
    metrics: dict


@dataclass(frozen=True)
class SearchTables:
    discovery: list[dict]
    validation: list[dict]
    full: list[dict]


Selector = Callable[[PeriodContext, RuleSpec], list[int]]


def load_json(path: Path) -> object:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_contexts() -> list[PeriodContext]:
    payload = load_json(DATASET_PATH)
    history = load_json(HISTORY_PATH)
    records = sorted(payload["records"], key=lambda row: int(row["period"]))
    draws_by_period = {
        int(row["period"]): tuple(int(n) for n in row["numbers"])
        for row in history
    }
    periods = sorted(draws_by_period)
    contexts: list[PeriodContext] = []
    for record in records:
        period = int(record["period"])
        prior = tuple(draws_by_period[p] for p in periods if p < period)
        if not prior:
            raise ValueError(f"no prior draws for period {period}")
        contexts.append(PeriodContext(record=record, prior_draws=prior))
    return contexts


def pool(ctx: PeriodContext) -> list[int]:
    return [int(n) for n in ctx.record["pool"]]


def draw_set(ctx: PeriodContext) -> set[int]:
    return {int(n) for n in ctx.record["draw20"]}


def score_map(ctx: PeriodContext) -> dict[int, float]:
    return {int(num): float(val) for num, val in ctx.record["pool_scored"].items()}


def z_normalize(values: dict[int, float]) -> dict[int, float]:
    avg = mean(values.values())
    variance = mean((value - avg) ** 2 for value in values.values())
    std = math.sqrt(variance)
    if std == 0:
        return {number: 0.0 for number in values}
    return {number: (value - avg) / std for number, value in values.items()}


def history_counts(ctx: PeriodContext, window: int) -> Counter[int]:
    counts: Counter[int] = Counter()
    for draw in ctx.prior_draws[-window:]:
        counts.update(draw)
    return counts


def consensus_counts(ctx: PeriodContext) -> Counter[int]:
    counts: Counter[int] = Counter()
    for entry in ctx.record["per_policy"]:
        counts.update(int(n) for n in entry["ticket"])
    return counts


def gap_since_seen(ctx: PeriodContext) -> dict[int, int]:
    gaps: dict[int, int] = {}
    for number in pool(ctx):
        gap = 1
        for draw in reversed(ctx.prior_draws):
            if number in draw:
                break
            gap += 1
        gaps[number] = gap
    return gaps


def tail_pressure(ctx: PeriodContext, window: int) -> dict[int, float]:
    tail_counts: Counter[int] = Counter()
    for draw in ctx.prior_draws[-window:]:
        tail_counts.update(number % TAIL_MOD for number in draw)
    return {number: float(tail_counts[number % TAIL_MOD]) for number in pool(ctx)}


def zone_pressure(ctx: PeriodContext, window: int) -> dict[int, float]:
    zone_counts: Counter[int] = Counter()
    for draw in ctx.prior_draws[-window:]:
        zone_counts.update((number - 1) // ZONE_SIZE for number in draw)
    return {number: float(zone_counts[(number - 1) // ZONE_SIZE]) for number in pool(ctx)}


def neighbor_echo(ctx: PeriodContext) -> dict[int, float]:
    recent = set().union(*(set(draw) for draw in ctx.prior_draws[-RECENT_SHORT_WINDOW:]))
    return {
        number: float((number - 1 in recent) + (number + 1 in recent))
        for number in pool(ctx)
    }


def pool_cluster(ctx: PeriodContext) -> dict[int, float]:
    candidates = pool(ctx)
    return {
        number: float(sum(0 < abs(number - other) <= CLUSTER_DISTANCE for other in candidates))
        for number in candidates
    }


def binary_feature(ctx: PeriodContext, seen_window: int) -> dict[int, float]:
    recent = set().union(*(set(draw) for draw in ctx.prior_draws[-seen_window:]))
    return {number: float(number in recent) for number in pool(ctx)}


def mirror_feature(ctx: PeriodContext) -> dict[int, float]:
    recent = set().union(*(set(draw) for draw in ctx.prior_draws[-RECENT_SHORT_WINDOW:]))
    return {number: float(MIRROR_SUM - number in recent) for number in pool(ctx)}


def phase_feature(ctx: PeriodContext, modulus: int) -> dict[int, float]:
    period = int(ctx.record["period"])
    return {number: float(number % modulus == period % modulus) for number in pool(ctx)}


def feature_table(ctx: PeriodContext) -> dict[str, dict[int, float]]:
    scores = score_map(ctx)
    gaps = gap_since_seen(ctx)
    count_values = {number: float(consensus_counts(ctx)[number]) for number in pool(ctx)}
    gap_wave_short = {number: math.cos(math.tau * gaps[number] / GAP_WAVE_SHORT) for number in pool(ctx)}
    gap_wave_long = {number: math.cos(math.tau * gaps[number] / GAP_WAVE_LONG) for number in pool(ctx)}
    table = {
        "score_z": z_normalize(scores),
        "count_z": z_normalize(count_values),
        "repeat1": binary_feature(ctx, 1),
        "repeat2": binary_feature(ctx, 2),
        "hot8_z": z_normalize({n: float(history_counts(ctx, RECENT_FAST_WINDOW)[n]) for n in pool(ctx)}),
        "hot21_z": z_normalize({n: float(history_counts(ctx, RECENT_LONG_WINDOW)[n]) for n in pool(ctx)}),
        "gap_z": z_normalize({n: float(gaps[n]) for n in pool(ctx)}),
        "gap_wave7_z": z_normalize(gap_wave_short),
        "gap_wave13_z": z_normalize(gap_wave_long),
        "tail8_z": z_normalize(tail_pressure(ctx, RECENT_FAST_WINDOW)),
        "tail21_z": z_normalize(tail_pressure(ctx, RECENT_LONG_WINDOW)),
        "zone8_z": z_normalize(zone_pressure(ctx, RECENT_FAST_WINDOW)),
        "mirror3": mirror_feature(ctx),
        "neighbor3_z": z_normalize(neighbor_echo(ctx)),
        "cluster_z": z_normalize(pool_cluster(ctx)),
    }
    for modulus in PERIOD_PHASE_MODS:
        table[f"phase{modulus}"] = phase_feature(ctx, modulus)
    return table


def rank_select(ctx: PeriodContext, rule: RuleSpec) -> list[int]:
    table = feature_table(ctx)
    values = {}
    for number in pool(ctx):
        values[number] = sum(table[name][number] * weight for name, weight in rule.number_weights)
    return sorted(pool(ctx), key=lambda number: (-values[number], number))[:SET_SIZE]


def ticket_feature(ctx: PeriodContext, combo: tuple[int, ...], name: str) -> float:
    if name.startswith(REPEAT_TARGET_PREFIX):
        target = int(name.removeprefix(REPEAT_TARGET_PREFIX))
        repeat_count = len(set(combo).intersection(ctx.prior_draws[-1]))
        return -float(abs(repeat_count - target))
    if name == "repeat1_count":
        return float(len(set(combo).intersection(ctx.prior_draws[-1])))
    if name == "tail_diversity":
        return float(len({number % TAIL_MOD for number in combo}))
    if name == "zone_coverage":
        return float(len({(number - 1) // ZONE_SIZE for number in combo}))
    if name == "parity_balance":
        odds = sum(number % 2 for number in combo)
        return -float(abs(odds - BALANCE_TARGET))
    if name == "low_high_balance":
        lows = sum(number <= LOW_HIGH_SPLIT for number in combo)
        return -float(abs(lows - BALANCE_TARGET))
    if name == "adjacency_count":
        return float(sum(abs(a - b) == ADJACENT_DISTANCE for a, b in combinations(combo, PAIR_SIZE)))
    if name == "mirror_pairs":
        numbers = set(combo)
        return float(sum(MIRROR_SUM - number in numbers for number in combo) / 2)
    if name == "phase5_count":
        period_mod = int(ctx.record["period"]) % PHASE5_MODULUS
        return float(sum(number % PHASE5_MODULUS == period_mod for number in combo))
    raise KeyError(name)


def combo_select(ctx: PeriodContext, rule: RuleSpec) -> list[int]:
    table = feature_table(ctx)
    best_score = -math.inf
    best_combo: tuple[int, ...] | None = None
    for combo in combinations(pool(ctx), SET_SIZE):
        score = number_score_sum(combo, table, rule) + ticket_score(ctx, combo, rule)
        if best_combo is None or score > best_score or (score == best_score and combo < best_combo):
            best_score = score
            best_combo = combo
    if best_combo is None:
        raise ValueError(f"no {SET_SIZE}-code combo for period {ctx.record['period']}")
    return list(best_combo)


def number_score_sum(combo: tuple[int, ...], table: dict, rule: RuleSpec) -> float:
    total = 0.0
    for number in combo:
        total += sum(table[name][number] * weight for name, weight in rule.number_weights)
    return total


def ticket_score(ctx: PeriodContext, combo: tuple[int, ...], rule: RuleSpec) -> float:
    return sum(ticket_feature(ctx, combo, name) * weight for name, weight in rule.ticket_weights)


def apply_rule(ctx: PeriodContext, rule: RuleSpec) -> list[int]:
    if rule.kind == "rank":
        return rank_select(ctx, rule)
    if rule.kind == "combo":
        return combo_select(ctx, rule)
    raise ValueError(f"unknown rule kind: {rule.kind}")


def weight_label(weights: tuple[tuple[str, float], ...]) -> str:
    return "+".join(f"{name}{weight:+g}" for name, weight in weights)


def make_rank_rules() -> list[RuleSpec]:
    rules: list[RuleSpec] = []
    for feature in BASELINE_FEATURES + CREATIVE_FEATURES:
        for weight in (-1.0, 1.0):
            weights = ((feature, weight),)
            rules.append(RuleSpec(f"rank:{weight_label(weights)}", "rank_unary", "rank", weights))
    for anchor in ANCHOR_FEATURES:
        for feature in CREATIVE_FEATURES:
            for weight in WEIGHT_VALUES:
                weights = ((anchor, 1.0), (feature, weight))
                rules.append(RuleSpec(f"rank:{weight_label(weights)}", "rank_pair", "rank", weights))
    for feature in CREATIVE_FEATURES:
        for weight in WEIGHT_VALUES:
            weights = (("score_z", 1.0), ("count_z", 1.0), (feature, weight))
            rules.append(RuleSpec(f"rank:{weight_label(weights)}", "rank_triple", "rank", weights))
    return rules


def make_combo_rules() -> list[RuleSpec]:
    rules: list[RuleSpec] = []
    base = (("score_z", 1.0), ("count_z", 1.0))
    for target in REPEAT_TARGETS:
        ticket = ((f"{REPEAT_TARGET_PREFIX}{target}", 1.0),)
        rules.append(RuleSpec(f"combo:repeat_target_{target}", "combo_repeat", "combo", base, ticket))
    for ticket_feature_name in TICKET_FEATURES:
        for weight in WEIGHT_VALUES:
            ticket = ((ticket_feature_name, weight),)
            name = f"combo:{weight_label(base)}|{weight_label(ticket)}"
            rules.append(RuleSpec(name, "combo_shape", "combo", base, ticket))
    for feature in ("mirror3", "tail8_z", "gap_wave7_z", "phase5", "cluster_z"):
        for ticket_feature_name in ("tail_diversity", "zone_coverage", "adjacency_count"):
            weights = (("score_z", 1.0), (feature, 1.0))
            ticket = ((ticket_feature_name, 1.0),)
            name = f"combo:{weight_label(weights)}|{weight_label(ticket)}"
            rules.append(RuleSpec(name, "combo_hybrid", "combo", weights, ticket))
    return rules


def build_rules() -> list[RuleSpec]:
    seen: set[str] = set()
    rules: list[RuleSpec] = []
    for rule in make_rank_rules() + make_combo_rules():
        if rule.name in seen:
            continue
        seen.add(rule.name)
        rules.append(rule)
    return rules


def hit_overlap(ctx: PeriodContext, chosen: list[int]) -> int:
    if len(set(chosen)) != SET_SIZE:
        raise ValueError(f"rule produced {len(set(chosen))} unique numbers: {chosen}")
    return len(set(chosen).intersection(draw_set(ctx)))


def overlaps_for_rule(contexts: list[PeriodContext], rule: RuleSpec) -> list[int]:
    return [hit_overlap(ctx, apply_rule(ctx, rule)) for ctx in contexts]


def pool_random_probability(ctx: PeriodContext, threshold: int) -> float:
    hit_in_pool = len(set(pool(ctx)).intersection(draw_set(ctx)))
    pool_size = len(pool(ctx))
    probability = 0.0
    for hits in range(threshold, SET_SIZE + 1):
        misses = SET_SIZE - hits
        if hits <= hit_in_pool and misses <= pool_size - hit_in_pool:
            probability += math.comb(hit_in_pool, hits) * math.comb(pool_size - hit_in_pool, misses)
    return probability / math.comb(pool_size, SET_SIZE)


def poisson_binomial(probabilities: list[float]) -> dict:
    distribution = [1.0]
    for probability in probabilities:
        next_dist = [0.0] * (len(distribution) + 1)
        for index, value in enumerate(distribution):
            next_dist[index] += value * (1.0 - probability)
            next_dist[index + 1] += value * probability
        distribution = next_dist
    avg = sum(probabilities)
    variance = sum(probability * (1.0 - probability) for probability in probabilities)
    tails = {count: sum(distribution[count:]) for count in range(len(distribution))}
    return {"mean": avg, "std": math.sqrt(variance), "tails": tails}


def null_for_split(contexts: list[PeriodContext]) -> dict:
    return {
        "mid4": poisson_binomial([pool_random_probability(ctx, MID4_THRESHOLD) for ctx in contexts]),
        "mid5": poisson_binomial([pool_random_probability(ctx, MID5_THRESHOLD) for ctx in contexts]),
    }


def metrics_for_overlaps(overlaps: list[int], nulls: dict) -> dict:
    mid4 = sum(overlap >= MID4_THRESHOLD for overlap in overlaps)
    mid5 = sum(overlap >= MID5_THRESHOLD for overlap in overlaps)
    exact6 = sum(overlap == SET_SIZE for overlap in overlaps)
    return {
        "n_periods": len(overlaps),
        "avg": round(mean(overlaps), 4),
        "ge3": sum(overlap >= MID3_THRESHOLD for overlap in overlaps),
        "ge4": mid4,
        "ge5": mid5,
        "zero": overlaps.count(0),
        "min": min(overlaps),
        "max": max(overlaps),
        "exact": exact6,
        "z_ge4": round((mid4 - nulls["mid4"]["mean"]) / nulls["mid4"]["std"], 4),
        "p_ge4": round(nulls["mid4"]["tails"][mid4], 8),
        "z_ge5": round((mid5 - nulls["mid5"]["mean"]) / nulls["mid5"]["std"], 4),
        "p_ge5": round(nulls["mid5"]["tails"][mid5], 8),
    }


def evaluate_rule(contexts: list[PeriodContext], nulls: dict, rule: RuleSpec) -> SplitResult:
    overlaps = overlaps_for_rule(contexts, rule)
    return SplitResult(split="", metrics=metrics_for_overlaps(overlaps, nulls))


def result_row(rule: RuleSpec, split_name: str, split: SplitResult) -> dict:
    row = {
        "name": rule.name,
        "family": rule.family,
        "kind": rule.kind,
        "split": split_name,
    }
    row.update(split.metrics)
    return row


def search_rules(contexts: list[PeriodContext], rules: list[RuleSpec]) -> dict:
    discovery = contexts[:DISCOVERY_PERIODS]
    validation = contexts[DISCOVERY_PERIODS:]
    discovery_nulls = null_for_split(discovery)
    validation_nulls = null_for_split(validation)
    discovery_rows = []
    for rule in rules:
        split = evaluate_rule(discovery, discovery_nulls, rule)
        discovery_rows.append(result_row(rule, "discovery", split))
    discovery_rows.sort(key=lambda row: (-row["ge4"], row["p_ge4"], -row["avg"], row["name"]))
    finalists = [find_rule(rules, row["name"]) for row in discovery_rows[:FINALIST_COUNT]]

    validation_rows = []
    for rule in finalists:
        split = evaluate_rule(validation, validation_nulls, rule)
        validation_rows.append(result_row(rule, "validation", split))
    validation_rows.sort(key=lambda row: (-row["ge4"], row["p_ge4"], -row["avg"], row["name"]))

    full_nulls = null_for_split(contexts)
    full_rows = []
    for rule in finalists:
        split = evaluate_rule(contexts, full_nulls, rule)
        full_rows.append(result_row(rule, "full_descriptive", split))
    full_rows.sort(key=lambda row: (-row["ge4"], row["p_ge4"], -row["avg"], row["name"]))
    tables = SearchTables(discovery=discovery_rows, validation=validation_rows, full=full_rows)
    return build_payload(contexts, rules, tables)


def find_rule(rules: list[RuleSpec], name: str) -> RuleSpec:
    for rule in rules:
        if rule.name == name:
            return rule
    raise KeyError(name)


def build_payload(contexts: list[PeriodContext], rules: list[RuleSpec], tables: SearchTables) -> dict:
    best = tables.validation[0]
    return {
        "meta": {
            "n_periods": len(contexts),
            "discovery_periods": DISCOVERY_PERIODS,
            "validation_periods": len(contexts) - DISCOVERY_PERIODS,
            "rules_generated": len(rules),
            "finalists": FINALIST_COUNT,
            "validation_bonferroni_alpha": round(FAMILY_WISE_ALPHA / FINALIST_COUNT, 8),
            "best_validation_rule": best["name"],
            "best_validation_bonferroni_p": round(min(1.0, best["p_ge4"] * FINALIST_COUNT), 8),
            "baseline": "exact per-period random 6 from the same Stage126 pool",
            "claim_rule": "Discovery ranks are hypothesis generation only; validation is the claim gate.",
        },
        "discovery_top": tables.discovery[:REPORT_ROWS],
        "validation_finalists": tables.validation,
        "full_descriptive_finalists": tables.full,
    }


def write_outputs(payload: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def build_summary(payload: dict) -> str:
    meta = payload["meta"]
    best = payload["validation_finalists"][0]
    lines = [
        "# Stage128 — 天马行空池内规则语法搜索",
        "",
        f"规则语法生成 {meta['rules_generated']} 条规则；前 {meta['discovery_periods']} 期发现，后 {meta['validation_periods']} 期验证。",
        f"基准: {meta['baseline']}。",
        "",
        "## 验证结论",
        "",
        (
            f"验证集最佳 `{best['name']}`: ge4={best['ge4']}, avg={best['avg']}, "
            f"z={best['z_ge4']}, raw p={best['p_ge4']:.4f}, "
            f"Bonferroni p={meta['best_validation_bonferroni_p']:.4f}。"
        ),
        "",
        "## 验证集 finalists",
        "",
        "| 规则 | family | ge4 | ge5 | avg | z | raw p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["validation_finalists"]:
        lines.append(
            f"| `{row['name']}` | {row['family']} | {row['ge4']} | {row['ge5']} | "
            f"{row['avg']:.3f} | {row['z_ge4']:.2f} | {row['p_ge4']:.4f} |"
        )
    lines.extend([
        "",
        "## 发现集 Top",
        "",
        "| 规则 | family | ge4 | ge5 | avg | z | raw p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in payload["discovery_top"]:
        lines.append(
            f"| `{row['name']}` | {row['family']} | {row['ge4']} | {row['ge5']} | "
            f"{row['avg']:.3f} | {row['z_ge4']:.2f} | {row['p_ge4']:.4f} |"
        )
    lines.extend([
        "",
        "## 口径",
        "",
        "- 规则包括镜像回声、尾数潮汐、遗漏波形、池内聚团、周期相位、组合形态等，不只是热冷重号。",
        "- full_descriptive 只作描述，不作显著性主张；主张只看验证集 finalists。",
        "- 指标含 avg/ge3/ge4/ge5/zero/min/max/exact，详见 JSON。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    contexts = load_contexts()
    rules = build_rules()
    payload = search_rules(contexts, rules)
    write_outputs(payload)
    best = payload["validation_finalists"][0]
    print(
        f"rules={payload['meta']['rules_generated']} "
        f"best_validation={best['name']} ge4={best['ge4']} "
        f"z={best['z_ge4']} p={best['p_ge4']} "
        f"bonf={payload['meta']['best_validation_bonferroni_p']}"
    )
    print(f"wrote {RESULTS_PATH}")
    print(f"wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
