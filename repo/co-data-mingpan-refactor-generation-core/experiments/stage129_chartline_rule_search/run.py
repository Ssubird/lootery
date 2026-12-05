"""Stage129: chart-line and consecutive-segment rule search inside Stage126 pools."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "experiments" / "stage126_mainarch_fushi6" / "dataset.json"
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
RESULTS_PATH = DIR / "chartline_results.json"
SUMMARY_PATH = DIR / "summary.md"

KENO_MIN = 1
KENO_MAX = 80
MIRROR_SUM = KENO_MAX + 1
SET_SIZE = 6
PAIR_SIZE = 2
MID3_THRESHOLD = 3
MID4_THRESHOLD = 4
MID5_THRESHOLD = 5
DISCOVERY_PERIODS = 120
FINALIST_COUNT = 12
REPORT_ROWS = 15
FAMILY_WISE_ALPHA = 0.05
TAIL_MOD = 10
ZONE_SIZE = 20
LOW_HIGH_SPLIT = 40
BALANCE_TARGET = SET_SIZE // 2
MAX_DIAGONAL_SLOPE = 12.0
PROJECTION_SCALE = 3.0
FIB_GAPS = (1, 2, 3, 5, 8, 13, 21, 34, 55)
PRIME_GAPS = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
WEIGHTS = (-2.0, -1.0, 1.0, 2.0)

LINE_FEATURES = (
    "rank_line3_z",
    "rank_line5_z",
    "rank_line8_z",
    "bounce_rank5_z",
    "mirror_rank5_z",
    "diag_line3_z",
    "diag_line5_z",
    "tail_line5_z",
    "tail_line8_z",
    "zone_line5_z",
    "run_endpoint1_z",
    "run_endpoint3_z",
    "run_body3_z",
    "run_center3_z",
    "run_bridge1_z",
    "fib_gap_z",
    "prime_gap_z",
)
ANCHOR_FEATURES = ("score_z", "count_z")
TICKET_FEATURES = (
    "tail_diversity",
    "zone_coverage",
    "parity_balance",
    "low_high_balance",
    "adjacency_count",
    "smooth_gaps",
    "line_vote_sum",
    "endpoint_vote_sum",
)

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
class TicketEval:
    ctx: PeriodContext
    combo: tuple[int, ...]
    table: dict[str, dict[int, float]]

@dataclass(frozen=True)
class BucketTrendSpec:
    window: int
    bucket_count: int
    bucket_fn: object

@dataclass(frozen=True)
class SearchTables:
    discovery: list[dict]
    validation: list[dict]
    full: list[dict]

def load_json(path: Path) -> object:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)

def load_contexts() -> list[PeriodContext]:
    payload = load_json(DATASET_PATH)
    history = load_json(HISTORY_PATH)
    records = sorted(payload["records"], key=lambda row: int(row["period"]))
    draws_by_period = {
        int(row["period"]): tuple(int(number) for number in row["numbers"])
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
    return [int(number) for number in ctx.record["pool"]]


def draw_set(ctx: PeriodContext) -> set[int]:
    return {int(number) for number in ctx.record["draw20"]}


def score_map(ctx: PeriodContext) -> dict[int, float]:
    return {int(number): float(value) for number, value in ctx.record["pool_scored"].items()}


def z_normalize(values: dict[int, float]) -> dict[int, float]:
    avg = mean(values.values())
    variance = mean((value - avg) ** 2 for value in values.values())
    std = math.sqrt(variance)
    if std == 0:
        return {number: 0.0 for number in values}
    return {number: (value - avg) / std for number, value in values.items()}


def consensus_counts(ctx: PeriodContext) -> Counter[int]:
    counts: Counter[int] = Counter()
    for entry in ctx.record["per_policy"]:
        counts.update(int(number) for number in entry["ticket"])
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


def distance_vote(number: int, targets: list[float], scale: float = PROJECTION_SCALE) -> float:
    if not targets:
        return 0.0
    return max(0.0, max(1.0 - abs(number - target) / scale for target in targets))


def reflect_number(value: float) -> float:
    reflected = value
    while reflected < KENO_MIN or reflected > KENO_MAX:
        if reflected < KENO_MIN:
            reflected = KENO_MIN + (KENO_MIN - reflected)
        if reflected > KENO_MAX:
            reflected = KENO_MAX - (reflected - KENO_MAX)
    return reflected


def rank_line_targets(ctx: PeriodContext, window: int, bounce: bool = False) -> list[float]:
    draws = [sorted(draw) for draw in ctx.prior_draws[-window:]]
    targets: list[float] = []
    for rank in range(len(draws[-1])):
        first = draws[0][rank]
        last = draws[-1][rank]
        slope = (last - first) / max(1, window - 1)
        projected = last + slope
        targets.append(reflect_number(projected) if bounce else projected)
    return targets


def diagonal_targets(ctx: PeriodContext, window: int) -> list[float]:
    last_draw = ctx.prior_draws[-1]
    targets: list[float] = []
    for offset in range(2, window + 1):
        older_draw = ctx.prior_draws[-offset]
        delta_t = offset - 1
        for start in older_draw:
            for end in last_draw:
                slope = (end - start) / delta_t
                if abs(slope) <= MAX_DIAGONAL_SLOPE:
                    targets.append(end + slope)
    return targets


def consecutive_runs(draw: tuple[int, ...]) -> list[tuple[int, ...]]:
    sorted_draw = sorted(draw)
    runs: list[list[int]] = []
    current: list[int] = []
    for number in sorted_draw:
        if not current or number == current[-1] + 1:
            current.append(number)
            continue
        runs.append(current)
        current = [number]
    if current:
        runs.append(current)
    return [tuple(run) for run in runs if len(run) >= 2]


def run_endpoint_targets(ctx: PeriodContext, window: int) -> list[float]:
    targets: list[float] = []
    for draw in ctx.prior_draws[-window:]:
        for run in consecutive_runs(draw):
            targets.extend([run[0] - 1, run[-1] + 1])
    return [target for target in targets if KENO_MIN <= target <= KENO_MAX]


def run_center_targets(ctx: PeriodContext, window: int) -> list[float]:
    targets: list[float] = []
    for draw in ctx.prior_draws[-window:]:
        for run in consecutive_runs(draw):
            targets.append((run[0] + run[-1]) / 2)
    return targets


def run_body_score(ctx: PeriodContext) -> dict[int, float]:
    values = {number: 0.0 for number in pool(ctx)}
    for draw in ctx.prior_draws[-3:]:
        for run in consecutive_runs(draw):
            for number in pool(ctx):
                if run[0] - 1 <= number <= run[-1] + 1:
                    values[number] += len(run)
    return values


def run_bridge_targets(ctx: PeriodContext) -> list[float]:
    runs = consecutive_runs(ctx.prior_draws[-1])
    targets: list[float] = []
    for left, right in zip(runs, runs[1:]):
        if 1 < right[0] - left[-1] <= SET_SIZE:
            targets.extend(range(left[-1] + 1, right[0]))
    return targets


def trend_counts_by_bucket(ctx: PeriodContext, spec: BucketTrendSpec) -> dict[int, float]:
    draws = ctx.prior_draws[-spec.window:]
    bucket_series: dict[int, list[int]] = {}
    for draw in draws:
        counts: Counter[int] = Counter(spec.bucket_fn(number) for number in draw)
        for bucket in range(spec.bucket_count):
            bucket_series.setdefault(bucket, []).append(counts[bucket])
    projected = {}
    for bucket, values in bucket_series.items():
        slope = (values[-1] - values[0]) / max(1, spec.window - 1)
        projected[bucket] = values[-1] + slope
    return projected


def bucket_projection(ctx: PeriodContext, spec: BucketTrendSpec) -> dict[int, float]:
    projected = trend_counts_by_bucket(ctx, spec)
    return {number: projected.get(spec.bucket_fn(number), 0.0) for number in pool(ctx)}


def gap_resonance(values: dict[int, int], targets: tuple[int, ...]) -> dict[int, float]:
    return {
        number: -float(min(abs(gap - target) for target in targets))
        for number, gap in values.items()
    }


def feature_from_targets(ctx: PeriodContext, targets: list[float]) -> dict[int, float]:
    return {number: distance_vote(number, targets) for number in pool(ctx)}


def feature_table(ctx: PeriodContext) -> dict[str, dict[int, float]]:
    counts = consensus_counts(ctx)
    gaps = gap_since_seen(ctx)
    rank5 = rank_line_targets(ctx, 5)
    table = {
        "score_z": z_normalize(score_map(ctx)),
        "count_z": z_normalize({n: float(counts[n]) for n in pool(ctx)}),
        "rank_line3_z": z_normalize(feature_from_targets(ctx, rank_line_targets(ctx, 3))),
        "rank_line5_z": z_normalize(feature_from_targets(ctx, rank5)),
        "rank_line8_z": z_normalize(feature_from_targets(ctx, rank_line_targets(ctx, 8))),
        "bounce_rank5_z": z_normalize(feature_from_targets(ctx, rank_line_targets(ctx, 5, bounce=True))),
        "mirror_rank5_z": z_normalize(feature_from_targets(ctx, [MIRROR_SUM - target for target in rank5])),
        "diag_line3_z": z_normalize(feature_from_targets(ctx, diagonal_targets(ctx, 3))),
        "diag_line5_z": z_normalize(feature_from_targets(ctx, diagonal_targets(ctx, 5))),
        "tail_line5_z": z_normalize(bucket_projection(ctx, BucketTrendSpec(5, TAIL_MOD, lambda n: n % TAIL_MOD))),
        "tail_line8_z": z_normalize(bucket_projection(ctx, BucketTrendSpec(8, TAIL_MOD, lambda n: n % TAIL_MOD))),
        "zone_line5_z": z_normalize(bucket_projection(ctx, BucketTrendSpec(5, KENO_MAX // ZONE_SIZE, lambda n: (n - 1) // ZONE_SIZE))),
        "run_endpoint1_z": z_normalize(feature_from_targets(ctx, run_endpoint_targets(ctx, 1))),
        "run_endpoint3_z": z_normalize(feature_from_targets(ctx, run_endpoint_targets(ctx, 3))),
        "run_body3_z": z_normalize(run_body_score(ctx)),
        "run_center3_z": z_normalize(feature_from_targets(ctx, run_center_targets(ctx, 3))),
        "run_bridge1_z": z_normalize(feature_from_targets(ctx, run_bridge_targets(ctx))),
        "fib_gap_z": z_normalize(gap_resonance(gaps, FIB_GAPS)),
        "prime_gap_z": z_normalize(gap_resonance(gaps, PRIME_GAPS)),
    }
    return table


def rank_select(ctx: PeriodContext, rule: RuleSpec) -> list[int]:
    table = feature_table(ctx)
    values = {}
    for number in pool(ctx):
        values[number] = sum(table[name][number] * weight for name, weight in rule.number_weights)
    return sorted(pool(ctx), key=lambda number: (-values[number], number))[:SET_SIZE]


def ticket_feature(case: TicketEval, name: str) -> float:
    combo = case.combo
    if name == "tail_diversity":
        return float(len({number % TAIL_MOD for number in combo}))
    if name == "zone_coverage":
        return float(len({(number - 1) // ZONE_SIZE for number in combo}))
    if name == "parity_balance":
        return -float(abs(sum(number % 2 for number in combo) - BALANCE_TARGET))
    if name == "low_high_balance":
        return -float(abs(sum(number <= LOW_HIGH_SPLIT for number in combo) - BALANCE_TARGET))
    if name == "adjacency_count":
        return float(sum(abs(a - b) == 1 for a, b in combinations(combo, PAIR_SIZE)))
    if name == "smooth_gaps":
        gaps = [b - a for a, b in zip(sorted(combo), sorted(combo)[1:])]
        return -float(max(gaps) - min(gaps))
    if name == "line_vote_sum":
        return sum(max(case.table[f][number], 0.0) for f in LINE_FEATURES[:9] for number in combo)
    if name == "endpoint_vote_sum":
        features = ("run_endpoint1_z", "run_endpoint3_z", "run_bridge1_z")
        return sum(max(case.table[f][number], 0.0) for f in features for number in combo)
    raise KeyError(name)


def combo_select(ctx: PeriodContext, rule: RuleSpec) -> list[int]:
    table = feature_table(ctx)
    best_combo: tuple[int, ...] | None = None
    best_score = -math.inf
    for combo in combinations(pool(ctx), SET_SIZE):
        case = TicketEval(ctx=ctx, combo=combo, table=table)
        score = number_score(combo, table, rule) + ticket_score(case, rule)
        if best_combo is None or score > best_score or (score == best_score and combo < best_combo):
            best_combo = combo
            best_score = score
    if best_combo is None:
        raise ValueError(f"no {SET_SIZE}-code combo for period {ctx.record['period']}")
    return list(best_combo)


def number_score(combo: tuple[int, ...], table: dict, rule: RuleSpec) -> float:
    return sum(table[name][number] * weight for number in combo for name, weight in rule.number_weights)


def ticket_score(case: TicketEval, rule: RuleSpec) -> float:
    return sum(ticket_feature(case, name) * weight for name, weight in rule.ticket_weights)


def apply_rule(ctx: PeriodContext, rule: RuleSpec) -> list[int]:
    if rule.kind == "rank":
        return rank_select(ctx, rule)
    if rule.kind == "combo":
        return combo_select(ctx, rule)
    raise ValueError(f"unknown rule kind: {rule.kind}")


def weight_label(weights: tuple[tuple[str, float], ...]) -> str:
    return "+".join(f"{name}{weight:+g}" for name, weight in weights)


def build_rules() -> list[RuleSpec]:
    rules: list[RuleSpec] = []
    for feature in LINE_FEATURES:
        for weight in (-1.0, 1.0):
            number_weights = ((feature, weight),)
            rules.append(RuleSpec(f"rank:{weight_label(number_weights)}", "line_unary", "rank", number_weights))
    for anchor in ANCHOR_FEATURES:
        for feature in LINE_FEATURES:
            for weight in WEIGHTS:
                number_weights = ((anchor, 1.0), (feature, weight))
                rules.append(RuleSpec(f"rank:{weight_label(number_weights)}", "line_pair", "rank", number_weights))
    for feature in LINE_FEATURES:
        for weight in WEIGHTS:
            number_weights = (("score_z", 1.0), ("count_z", 1.0), (feature, weight))
            rules.append(RuleSpec(f"rank:{weight_label(number_weights)}", "line_triple", "rank", number_weights))
    for feature in LINE_FEATURES:
        for ticket_name in TICKET_FEATURES:
            number_weights = (("score_z", 1.0), (feature, 1.0))
            ticket_weights = ((ticket_name, 1.0),)
            name = f"combo:{weight_label(number_weights)}|{weight_label(ticket_weights)}"
            rules.append(RuleSpec(name, "line_combo", "combo", number_weights, ticket_weights))
    return dedupe_rules(rules)


def dedupe_rules(rules: list[RuleSpec]) -> list[RuleSpec]:
    seen: set[str] = set()
    unique: list[RuleSpec] = []
    for rule in rules:
        if rule.name in seen:
            continue
        seen.add(rule.name)
        unique.append(rule)
    return unique


def hit_overlap(ctx: PeriodContext, chosen: list[int]) -> int:
    if len(set(chosen)) != SET_SIZE:
        raise ValueError(f"rule produced {len(set(chosen))} unique numbers: {chosen}")
    return len(set(chosen).intersection(draw_set(ctx)))


def overlaps_for_rule(contexts: list[PeriodContext], rule: RuleSpec) -> list[int]:
    return [hit_overlap(ctx, apply_rule(ctx, rule)) for ctx in contexts]


def pool_random_probability(ctx: PeriodContext, threshold: int) -> float:
    hit_in_pool = len(set(pool(ctx)).intersection(draw_set(ctx)))
    pool_size = len(pool(ctx))
    total = 0
    for hits in range(threshold, SET_SIZE + 1):
        misses = SET_SIZE - hits
        if hits <= hit_in_pool and misses <= pool_size - hit_in_pool:
            total += math.comb(hit_in_pool, hits) * math.comb(pool_size - hit_in_pool, misses)
    return total / math.comb(pool_size, SET_SIZE)


def poisson_binomial(probabilities: list[float]) -> dict:
    distribution = [1.0]
    for probability in probabilities:
        next_distribution = [0.0] * (len(distribution) + 1)
        for index, value in enumerate(distribution):
            next_distribution[index] += value * (1.0 - probability)
            next_distribution[index + 1] += value * probability
        distribution = next_distribution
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
    ge4 = sum(overlap >= MID4_THRESHOLD for overlap in overlaps)
    ge5 = sum(overlap >= MID5_THRESHOLD for overlap in overlaps)
    return {
        "n_periods": len(overlaps),
        "avg": round(mean(overlaps), 4),
        "ge3": sum(overlap >= MID3_THRESHOLD for overlap in overlaps),
        "ge4": ge4,
        "ge5": ge5,
        "zero": overlaps.count(0),
        "min": min(overlaps),
        "max": max(overlaps),
        "exact": sum(overlap == SET_SIZE for overlap in overlaps),
        "z_ge4": round((ge4 - nulls["mid4"]["mean"]) / nulls["mid4"]["std"], 4),
        "p_ge4": round(nulls["mid4"]["tails"][ge4], 8),
        "z_ge5": round((ge5 - nulls["mid5"]["mean"]) / nulls["mid5"]["std"], 4),
        "p_ge5": round(nulls["mid5"]["tails"][ge5], 8),
    }


def result_row(rule: RuleSpec, split: str, metrics: dict) -> dict:
    row = {"name": rule.name, "family": rule.family, "kind": rule.kind, "split": split}
    row.update(metrics)
    return row


def evaluate_rules(contexts: list[PeriodContext], rules: list[RuleSpec], split: str) -> list[dict]:
    nulls = null_for_split(contexts)
    rows = []
    for rule in rules:
        metrics = metrics_for_overlaps(overlaps_for_rule(contexts, rule), nulls)
        rows.append(result_row(rule, split, metrics))
    rows.sort(key=lambda row: (-row["ge4"], row["p_ge4"], -row["avg"], row["name"]))
    return rows


def find_rule(rules: list[RuleSpec], name: str) -> RuleSpec:
    for rule in rules:
        if rule.name == name:
            return rule
    raise KeyError(name)


def search(contexts: list[PeriodContext], rules: list[RuleSpec]) -> dict:
    discovery = contexts[:DISCOVERY_PERIODS]
    validation = contexts[DISCOVERY_PERIODS:]
    discovery_rows = evaluate_rules(discovery, rules, "discovery")
    finalists = [find_rule(rules, row["name"]) for row in discovery_rows[:FINALIST_COUNT]]
    validation_rows = evaluate_rules(validation, finalists, "validation")
    full_rows = evaluate_rules(contexts, finalists, "full_descriptive")
    tables = SearchTables(discovery=discovery_rows, validation=validation_rows, full=full_rows)
    return build_payload(contexts, rules, tables)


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
            "claim_rule": "discovery only proposes rules; validation is the claim gate",
        },
        "discovery_top": tables.discovery[:REPORT_ROWS],
        "validation_finalists": tables.validation,
        "full_descriptive_finalists": tables.full,
    }


def build_summary(payload: dict) -> str:
    meta = payload["meta"]
    best = payload["validation_finalists"][0]
    lines = [
        "# Stage129 — chart-line / consecutive-segment pool rule search",
        "",
        f"Generated {meta['rules_generated']} chart-line rules; first {meta['discovery_periods']} periods discover, last {meta['validation_periods']} validate.",
        f"Baseline: {meta['baseline']}.",
        "",
        "## Validation Verdict",
        "",
        (
            f"Best validation `{best['name']}`: ge4={best['ge4']}, ge5={best['ge5']}, "
            f"avg={best['avg']}, z={best['z_ge4']}, raw p={best['p_ge4']:.4f}, "
            f"Bonferroni p={meta['best_validation_bonferroni_p']:.4f}."
        ),
        "",
        "## Validation Finalists",
        "",
        "| rule | family | ge4 | ge5 | avg | z | raw p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["validation_finalists"]:
        lines.append(format_row(row))
    lines.extend(["", "## Discovery Top", "", "| rule | family | ge4 | ge5 | avg | z | raw p |", "|---|---|---:|---:|---:|---:|---:|"])
    for row in payload["discovery_top"]:
        lines.append(format_row(row))
    lines.extend([
        "",
        "## Scope",
        "",
        "- Features include rank projection lines, diagonal chart lines, bounce/mirror lines, consecutive-run endpoint extension, run centers, run bridges, tail trend lines, zone drift, and Fibonacci/prime gap resonance.",
        "- Full-period rows are descriptive only; validation finalists are the only claim gate.",
        "- Metrics include avg/ge3/ge4/ge5/zero/min/max/exact in JSON.",
    ])
    return "\n".join(lines) + "\n"


def format_row(row: dict) -> str:
    return (
        f"| `{row['name']}` | {row['family']} | {row['ge4']} | {row['ge5']} | "
        f"{row['avg']:.3f} | {row['z_ge4']:.2f} | {row['p_ge4']:.4f} |"
    )


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    contexts = load_contexts()
    rules = build_rules()
    payload = search(contexts, rules)
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")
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
