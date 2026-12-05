"""Stage115 - optimize 福彩3D / 排列三定位直选复式 under fixed budgets."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.multi_lottery.specs import BASE_STAKE, THREED_PRIZES, get_spec
from experiments.stage115_digit3_positional_optimizer.reporting import markdown
from experiments.stage115_digit3_positional_optimizer.rules import DIGITS, RULE_NAMES, RuleRequest, rank_digits

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v155_stage115_digit3_positional_optimizer_20260603"
DATA_DIR = ROOT / "data" / "raw" / "multi_lottery"
POSITION_NAMES = ("hundreds", "tens", "ones")
USER_FIXED_POOLS = ((0, 2, 5, 6), (1, 3, 5, 9, 7), (0, 1, 3, 6, 8))
WINDOWS = (30, 60, 120, 180, 365, 720)
BUDGETS = {"budget100": (30, 100), "budget150": (101, 150)}
TRAIN_PERIODS = 720
HOLDOUT_PERIODS = 240
RECENT_PERIODS = 240
LONG_PERIODS = 720
MAX_RECOMMENDATIONS_PER_TIER = 1
TOP_HOLDOUT_ROWS = 20


@dataclass(frozen=True)
class Config:
    lotteries: tuple[str, ...] = ("3d", "pl3")
    output_dir: Path = DEFAULT_OUTPUT
    train_periods: int = TRAIN_PERIODS
    holdout_periods: int = HOLDOUT_PERIODS
    recent_periods: int = RECENT_PERIODS
    long_periods: int = LONG_PERIODS


@dataclass(frozen=True)
class Candidate:
    name: str
    rules: tuple[str, str, str]
    window: int
    widths: tuple[int, int, int]
    tier: str


@dataclass(frozen=True)
class Segment:
    name: str
    rows: Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class HitCache:
    rows: Sequence[Mapping[str, Any]]
    all_indices: tuple[int, ...]
    segment_offsets: Mapping[str, tuple[int, ...]]
    vectors: Mapping[tuple[str, int, int, int], tuple[bool, ...]]


@dataclass(frozen=True)
class CandidateContext:
    candidate: Candidate
    segments: Mapping[str, Segment]
    cache: HitCache


def run(config: Config) -> dict[str, Any]:
    reports = [lottery_report(lottery, config) for lottery in config.lotteries]
    payload = payload_for(config, reports)
    write_outputs(payload, config.output_dir)
    return payload


def lottery_report(lottery: str, config: Config) -> dict[str, Any]:
    spec = get_spec(lottery)
    rows = load_history(lottery)
    segments = build_segments(rows, config)
    candidates = candidate_list()
    cache = build_hit_cache(rows, segments)
    evaluated = [candidate_payload(CandidateContext(candidate, segments, cache)) for candidate in candidates]
    train_ranked = rank_candidates(evaluated, key_name="train")
    holdout_ranked = rank_candidates(evaluated, key_name="holdout")
    return {
        "lottery": spec.key,
        "lottery_name": spec.name,
        "history_count": len(rows),
        "first_period": rows[0]["period"],
        "latest_period": rows[-1]["period"],
        "next_target_period": str(int(rows[-1]["period"]) + 1),
        "candidate_count": len(candidates),
        "recommendations": recommendations(train_ranked),
        "top_holdout": holdout_ranked[:TOP_HOLDOUT_ROWS],
        "user_fixed": user_fixed_payload(rows, segments),
    }


def load_history(lottery: str) -> list[dict[str, Any]]:
    path = DATA_DIR / f"{lottery}_history.json"
    rows = read_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"history must be a non-empty list: {path}")
    settled = [dict(row) for row in rows if row.get("main")]
    if not settled:
        raise ValueError(f"history contains no settled draws: {path}")
    return sorted(settled, key=lambda row: int(str(row["period"])))


def build_segments(rows: Sequence[Mapping[str, Any]], config: Config) -> dict[str, Segment]:
    minimum = config.train_periods + config.holdout_periods + max(WINDOWS)
    if len(rows) < minimum:
        raise ValueError(f"need at least {minimum} rows for Stage115, got {len(rows)}")
    holdout_start = len(rows) - config.holdout_periods
    train_start = holdout_start - config.train_periods
    return {
        "train": Segment("train", rows[train_start:holdout_start]),
        "holdout": Segment("holdout", rows[holdout_start:]),
        "recent": Segment("recent", rows[-config.recent_periods :]),
        "long": Segment("long", rows[-config.long_periods :]),
    }


def candidate_list() -> tuple[Candidate, ...]:
    out: list[Candidate] = []
    for tier, bounds in BUDGETS.items():
        for widths in width_options(bounds):
            out.extend(candidates_for_widths(tier, widths))
    return tuple(out)


def width_options(bounds: tuple[int, int]) -> tuple[tuple[int, int, int], ...]:
    min_tickets, max_tickets = bounds
    options = []
    for a in range(2, 8):
        for b in range(2, 8):
            for c in range(2, 8):
                tickets = a * b * c
                if min_tickets <= tickets <= max_tickets:
                    options.append((a, b, c))
    return tuple(sorted(options, key=lambda item: (math.prod(item), item)))


def candidates_for_widths(tier: str, widths: tuple[int, int, int]) -> list[Candidate]:
    out = []
    for window in WINDOWS:
        for rule in RULE_NAMES:
            rules = (rule, rule, rule)
            out.append(make_candidate(tier=tier, widths=widths, window=window, rules=rules))
        for rules in mixed_rule_sets():
            out.append(make_candidate(tier=tier, widths=widths, window=window, rules=rules))
    return out


def mixed_rule_sets() -> tuple[tuple[str, str, str], ...]:
    return (
        ("hot", "cold", "gap"),
        ("gap", "hot", "cold"),
        ("cold", "gap", "hot"),
        ("transition", "hot", "gap"),
        ("neighbor", "transition", "hot"),
        ("mirror", "gap", "hot"),
        ("sum_mod", "hot", "cold"),
        ("recent", "gap", "hot"),
    )


def make_candidate(
    *,
    tier: str,
    widths: tuple[int, int, int],
    window: int,
    rules: tuple[str, str, str],
) -> Candidate:
    label = f"{tier}_{width_label(widths)}_w{window}_{'-'.join(rules)}"
    return Candidate(label, rules, window, widths, tier)


def candidate_payload(
    context: CandidateContext,
) -> dict[str, Any]:
    payload = base_candidate_payload(context.cache.rows, context.candidate)
    for name in context.segments:
        payload[name] = evaluate_segment(context.cache, context.candidate, name)
    payload.update(score_fields(payload))
    return payload


def base_candidate_payload(rows: Sequence[Mapping[str, Any]], candidate: Candidate) -> dict[str, Any]:
    return {
        "name": candidate.name,
        "tier": candidate.tier,
        "rules": list(candidate.rules),
        "window": candidate.window,
        "widths": list(candidate.widths),
        "widths_label": width_label(candidate.widths),
        "ticket_count": ticket_count(candidate.widths),
        "stake_per_period": stake_per_period(candidate.widths),
        "random_hit_rate": random_hit_rate(candidate.widths),
        "breakeven_hit_rate": breakeven_hit_rate(candidate.widths),
        "forward_pools": format_pools(pools_for(rows, len(rows), candidate)),
    }


def build_hit_cache(
    rows: Sequence[Mapping[str, Any]],
    segments: Mapping[str, Segment],
) -> HitCache:
    index_by_period = {str(row["period"]): idx for idx, row in enumerate(rows)}
    segment_indices = {
        name: tuple(index_by_period[str(row["period"])] for row in segment.rows)
        for name, segment in segments.items()
    }
    all_indices = tuple(sorted({index for indices in segment_indices.values() for index in indices}))
    offset_by_index = {index: offset for offset, index in enumerate(all_indices)}
    segment_offsets = {
        name: tuple(offset_by_index[index] for index in indices)
        for name, indices in segment_indices.items()
    }
    vectors = build_vectors(rows, all_indices)
    return HitCache(rows=rows, all_indices=all_indices, segment_offsets=segment_offsets, vectors=vectors)


def build_vectors(
    all_rows: Sequence[Mapping[str, Any]],
    all_indices: Sequence[int],
) -> dict[tuple[str, int, int, int], tuple[bool, ...]]:
    widths = tuple(range(2, 8))
    vectors: dict[tuple[str, int, int, int], tuple[bool, ...]] = {}
    for rule in RULE_NAMES:
        for window in WINDOWS:
            for position in range(3):
                rankings = [
                    rank_digits(all_rows, index, RuleRequest(rule=rule, window=window, position=position))
                    for index in all_indices
                ]
                draws = [int(all_rows[index]["main"][position]) for index in all_indices]
                for width in widths:
                    vectors[(rule, window, position, width)] = tuple(
                        digit in set(ranking[:width])
                        for digit, ranking in zip(draws, rankings, strict=True)
                    )
    return vectors


def evaluate_segment(cache: HitCache, candidate: Candidate, segment_name: str) -> dict[str, Any]:
    hits = segment_hits(cache, candidate, segment_name)
    segment = Segment(segment_name, [cache.rows[index] for index in segment_indices(cache, segment_name)])
    return summarize(segment, candidate.widths, hits)


def segment_hits(cache: HitCache, candidate: Candidate, segment_name: str) -> tuple[bool, ...]:
    offsets = cache.segment_offsets[segment_name]
    vectors = [
        cache.vectors[(candidate.rules[position], candidate.window, position, candidate.widths[position])]
        for position in range(3)
    ]
    return tuple(vectors[0][offset] and vectors[1][offset] and vectors[2][offset] for offset in offsets)


def segment_indices(cache: HitCache, segment_name: str) -> tuple[int, ...]:
    return tuple(cache.all_indices[offset] for offset in cache.segment_offsets[segment_name])


def pools_for(
    rows: Sequence[Mapping[str, Any]],
    index: int,
    candidate: Candidate,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    pools = []
    for position, rule in enumerate(candidate.rules):
        request = RuleRequest(rule=rule, window=candidate.window, position=position)
        pools.append(rank_digits(rows, index, request)[: candidate.widths[position]])
    return tuple(pools)  # type: ignore[return-value]


def hit(pools: Sequence[Sequence[int]], draw: Sequence[int]) -> bool:
    return all(int(draw[pos]) in set(int(digit) for digit in pools[pos]) for pos in range(3))


def summarize(segment: Segment, widths: tuple[int, int, int], hits: Sequence[bool]) -> dict[str, Any]:
    periods = len(segment.rows)
    hit_count = sum(1 for value in hits if value)
    stake = periods * stake_per_period(widths)
    gross = hit_count * THREED_PRIZES["zhixuan"]
    roi = (gross - stake) / stake if stake else 0.0
    hit_rate = hit_count / periods if periods else 0.0
    return {
        "periods": periods,
        "first_period": segment.rows[0]["period"] if segment.rows else "",
        "latest_period": segment.rows[-1]["period"] if segment.rows else "",
        "hit_count": hit_count,
        "hit_rate": round(hit_rate, 8),
        "lift_vs_random": round(hit_rate - random_hit_rate(widths), 8),
        "total_stake": round(float(stake), 4),
        "total_gross": round(float(gross), 4),
        "total_net": round(float(gross - stake), 4),
        "roi": round(float(roi), 8),
        "binomial_p": binomial_tail(periods, hit_count, random_hit_rate(widths)),
        "longest_miss_streak": longest_miss_streak(hits),
    }


def score_fields(row: Mapping[str, Any]) -> dict[str, Any]:
    holdout = row["holdout"]
    train = row["train"]
    candidate_count = candidate_count_for_tier(str(row["tier"]))
    bonf = min(1.0, float(holdout["binomial_p"]) * candidate_count)
    train_bonf = min(1.0, float(train["binomial_p"]) * candidate_count)
    return {
        "holdout_bonferroni_p": round(bonf, 8),
        "train_bonferroni_p": round(train_bonf, 8),
        "holdout_score": optimizer_score(row, "holdout", bonf),
        "train_score": optimizer_score(row, "train", train_bonf),
    }


def optimizer_score(row: Mapping[str, Any], segment_name: str, bonferroni_p: float) -> float:
    segment = row[segment_name]
    recent = row["recent"]
    long = row["long"]
    return round(
        float(segment["lift_vs_random"]) * 4.0
        + float(recent["lift_vs_random"]) * 1.0
        + float(long["lift_vs_random"]) * 1.0
        - max(0.0, bonferroni_p - 0.05) * 0.01,
        8,
    )


def rank_candidates(rows: Sequence[Mapping[str, Any]], *, key_name: str) -> list[dict[str, Any]]:
    score_name = f"{key_name}_score"
    bonf_name = f"{key_name}_bonferroni_p"
    return [
        dict(row)
        for row in sorted(
            rows,
            key=lambda row: (
                -float(row[score_name]),
                -float(row[key_name]["hit_rate"]),
                float(row[bonf_name]),
                int(row["ticket_count"]),
                row["name"],
            ),
        )
    ]


def recommendations(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for tier in BUDGETS:
        tier_rows = [row for row in rows if row["tier"] == tier]
        out.extend(dict(row) for row in tier_rows[:MAX_RECOMMENDATIONS_PER_TIER])
    return out


def user_fixed_payload(
    rows: Sequence[Mapping[str, Any]],
    segments: Mapping[str, Segment],
) -> dict[str, Any]:
    widths = (4, 5, 5)
    payload = {
        "name": "user_fixed_0256_13597_01368",
        "tier": "budget100",
        "rules": ["fixed", "fixed", "fixed"],
        "window": 0,
        "widths": list(widths),
        "widths_label": width_label(widths),
        "ticket_count": ticket_count(widths),
        "stake_per_period": stake_per_period(widths),
        "random_hit_rate": random_hit_rate(widths),
        "breakeven_hit_rate": breakeven_hit_rate(widths),
        "forward_pools": format_pools(USER_FIXED_POOLS),
    }
    for name, segment in segments.items():
        hits = [hit(USER_FIXED_POOLS, row["main"]) for row in segment.rows]
        payload[name] = summarize(segment, widths, hits)
    return payload


def candidate_count_for_tier(tier: str) -> int:
    return len(width_options(BUDGETS[tier])) * len(WINDOWS) * (len(RULE_NAMES) + len(mixed_rule_sets()))


def ticket_count(widths: tuple[int, int, int]) -> int:
    return math.prod(widths)


def stake_per_period(widths: tuple[int, int, int]) -> float:
    return float(ticket_count(widths) * BASE_STAKE)


def random_hit_rate(widths: tuple[int, int, int]) -> float:
    return math.prod(width / len(DIGITS) for width in widths)


def breakeven_hit_rate(widths: tuple[int, int, int]) -> float:
    return stake_per_period(widths) / THREED_PRIZES["zhixuan"]


def width_label(widths: tuple[int, int, int]) -> str:
    return "x".join(str(value) for value in widths)


def format_pools(pools: Sequence[Sequence[int]]) -> dict[str, str]:
    return {name: "".join(str(digit) for digit in pools[index]) for index, name in enumerate(POSITION_NAMES)}


def binomial_tail(periods: int, hits: int, probability: float) -> float:
    if hits <= 0:
        return 1.0
    if hits > periods:
        raise ValueError(f"hits cannot exceed periods: {hits}>{periods}")
    mass = (1.0 - probability) ** periods
    total = 0.0
    for k in range(0, periods + 1):
        if k >= hits:
            total += mass
        if k < periods:
            mass *= (periods - k) / (k + 1) * probability / (1.0 - probability)
    return round(min(1.0, max(0.0, total)), 8)


def longest_miss_streak(hits: Sequence[bool]) -> int:
    longest = current = 0
    for value in hits:
        current = 0 if value else current + 1
        longest = max(longest, current)
    return longest


def payload_for(config: Config, reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "stage": "stage115_digit3_positional_optimizer",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(config),
        "lotteries": list(reports),
        "verdict": verdict(reports),
    }


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "lotteries": list(config.lotteries),
        "output_dir": str(config.output_dir),
        "train_periods": config.train_periods,
        "holdout_periods": config.holdout_periods,
        "recent_periods": config.recent_periods,
        "long_periods": config.long_periods,
        "budget_tiers": [f"{name}={bounds[0]}..{bounds[1]}" for name, bounds in BUDGETS.items()],
        "rule_count": len(RULE_NAMES),
        "window_count": len(WINDOWS),
    }


def verdict(_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "production_allowed": False,
        "recommendation": "use optimizer output as shadow-only positional fushi candidates; do not promote without fresh OOS confirmation",
        "known_risk": "large candidate search creates max-of-N selection pressure even with holdout and Bonferroni disclosure",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage115_digit3_positional_optimizer_report.json", dict(payload))
    (output_dir / "stage115_digit3_positional_optimizer_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lotteries", default="3d,pl3")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-periods", type=int, default=TRAIN_PERIODS)
    parser.add_argument("--holdout-periods", type=int, default=HOLDOUT_PERIODS)
    parser.add_argument("--recent-periods", type=int, default=RECENT_PERIODS)
    parser.add_argument("--long-periods", type=int, default=LONG_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    lotteries = tuple(part.strip() for part in args.lotteries.split(",") if part.strip())
    return Config(lotteries, args.output_dir, args.train_periods, args.holdout_periods, args.recent_periods, args.long_periods)


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
