"""Walk-forward transfer study from Keno8 anchors to SSQ prediction regions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import comb, sqrt
from pathlib import Path
from typing import Callable, Mapping, Sequence

from co_data_mingpan.data.json_io import read_json, write_json

RED_UNIVERSE = tuple(range(1, 34))
BLUE_UNIVERSE = tuple(range(1, 17))
RED_POOL_SIZES = (12, 15, 18, 21, 24)
BLUE_POOL_SIZES = (4, 8)
WARMUP = 240
SELECTOR_WINDOW = 120


@dataclass(frozen=True)
class Draw:
    period: str
    red: frozenset[int]
    blue: int


@dataclass(frozen=True)
class RegionMetrics:
    periods: int
    average_hits: float
    ge4: int
    ge5: int
    all_hits: int


Ranker = Callable[[Sequence[Draw]], tuple[int, ...]]


def load_draws(path: Path) -> tuple[Draw, ...]:
    payload = read_json(path)
    if not isinstance(payload, list):
        raise TypeError(f"SSQ history must be a list: {path}")
    rows = [Draw(str(row["period"]), frozenset(int(n) for n in row["main"]), int(row["special"])) for row in payload]
    return tuple(sorted(rows, key=lambda row: int(row.period)))


def run(history_path: Path, output_path: Path) -> dict[str, object]:
    draws = load_draws(history_path)
    if len(draws) <= WARMUP:
        raise ValueError(f"SSQ transfer study needs more than {WARMUP} draws")
    red_rankers = red_strategies()
    blue_rankers = blue_strategies()
    red_rows = evaluate_red(draws, red_rankers)
    blue_rows = evaluate_blue(draws, blue_rankers)
    payload = {
        "experiment": "ssq_region_transfer",
        "method": "strict walk-forward; each target uses only earlier draws",
        "scope": {"draw_count": len(draws), "first_test": draws[WARMUP].period, "last_test": draws[-1].period},
        "red": red_rows,
        "blue": blue_rows,
        "zone_patterns": evaluate_zone_patterns(draws),
        "current": current_recommendation(draws, red_rows, blue_rows, red_rankers, blue_rankers),
        "interpretation": [
            "Compare only strategies with the same pool size.",
            "A larger pool raises coverage mechanically and is not predictive lift.",
            "Full-red coverage is a region event, not a jackpot guarantee; blue remains independent.",
        ],
    }
    write_json(output_path, payload)
    return payload


def red_strategies() -> dict[str, Ranker]:
    return {
        "hot30": lambda rows: frequency_rank(rows, RED_UNIVERSE, 30, reverse=True, field="red"),
        "cold50": lambda rows: frequency_rank(rows, RED_UNIVERSE, 50, reverse=False, field="red"),
        "omission": lambda rows: omission_rank(rows, RED_UNIVERSE, field="red"),
        "prev_pm1": red_neighbor_rank,
        "transition240": red_transition_rank,
        "keno_transfer": red_transfer_rank,
    }


def blue_strategies() -> dict[str, Ranker]:
    return {
        "hot30": lambda rows: frequency_rank(rows, BLUE_UNIVERSE, 30, reverse=True, field="blue"),
        "cold50": lambda rows: frequency_rank(rows, BLUE_UNIVERSE, 50, reverse=False, field="blue"),
        "omission": lambda rows: omission_rank(rows, BLUE_UNIVERSE, field="blue"),
        "prev_pm1": blue_neighbor_rank,
        "transition240": blue_transition_rank,
        "keno_transfer": blue_transfer_rank,
    }


def evaluate_red(draws: Sequence[Draw], rankers: Mapping[str, Ranker]) -> list[dict[str, object]]:
    hit_rows = strategy_hits(draws, rankers, target_field="red")
    hit_rows["rolling_selector"] = rolling_selector_hits(hit_rows)
    output = []
    for size in RED_POOL_SIZES:
        random_avg = 6.0 * size / len(RED_UNIVERSE)
        random_all = comb(size, 6) / comb(len(RED_UNIVERSE), 6)
        for name, by_size in hit_rows.items():
            hits = by_size[size]
            metrics = summarize(hits)
            split = len(hits) // 2
            first_half = summarize(hits[:split])
            second_half = summarize(hits[split:])
            recent500 = summarize(hits[-500:])
            output.append(
                {
                    "strategy": name,
                    "pool_size": size,
                    **metrics.__dict__,
                    "random_expected_avg": round(random_avg, 6),
                    "avg_lift": round(metrics.average_hits - random_avg, 6),
                    "first_half_avg_lift": round(first_half.average_hits - random_avg, 6),
                    "second_half_avg_lift": round(second_half.average_hits - random_avg, 6),
                    "recent500_avg_lift": round(recent500.average_hits - random_avg, 6),
                    "z_vs_random_avg": hypergeometric_z(metrics, size),
                    "random_all_probability": round(random_all, 8),
                }
            )
    return sorted(output, key=lambda row: (int(row["pool_size"]), -float(row["average_hits"])))


def evaluate_blue(draws: Sequence[Draw], rankers: Mapping[str, Ranker]) -> list[dict[str, object]]:
    output = []
    for name, ranker in rankers.items():
        rankings = [ranker(draws[:index]) for index in range(WARMUP, len(draws))]
        for size in BLUE_POOL_SIZES:
            hits = [int(draw.blue in ranking[:size]) for draw, ranking in zip(draws[WARMUP:], rankings)]
            rate = sum(hits) / len(hits)
            expected = size / len(BLUE_UNIVERSE)
            variance = expected * (1.0 - expected) / len(hits)
            output.append(
                {
                    "strategy": name,
                    "pool_size": size,
                    "periods": len(hits),
                    "hit_rate": round(rate, 6),
                    "random_expected_rate": round(expected, 6),
                    "rate_lift": round(rate - expected, 6),
                    "z_vs_random": round((rate - expected) / sqrt(variance), 4),
                }
            )
    return sorted(output, key=lambda row: (int(row["pool_size"]), -float(row["hit_rate"])))


def strategy_hits(
    draws: Sequence[Draw], rankers: Mapping[str, Ranker], *, target_field: str
) -> dict[str, dict[int, list[int]]]:
    result = {name: {size: [] for size in RED_POOL_SIZES} for name in rankers}
    for index in range(WARMUP, len(draws)):
        history = draws[:index]
        actual = set(getattr(draws[index], target_field))
        for name, ranker in rankers.items():
            ranking = ranker(history)
            for size in RED_POOL_SIZES:
                result[name][size].append(len(actual & set(ranking[:size])))
    return result


def rolling_selector_hits(rows: Mapping[str, Mapping[int, Sequence[int]]]) -> dict[int, list[int]]:
    output = {size: [] for size in RED_POOL_SIZES}
    names = tuple(rows)
    periods = len(next(iter(rows.values()))[RED_POOL_SIZES[0]])
    for size in RED_POOL_SIZES:
        for index in range(periods):
            start = max(0, index - SELECTOR_WINDOW)
            best = max(names, key=lambda name: (sum(rows[name][size][start:index]), name)) if index else names[0]
            output[size].append(int(rows[best][size][index]))
    return output


def summarize(hits: Sequence[int]) -> RegionMetrics:
    return RegionMetrics(
        periods=len(hits),
        average_hits=round(sum(hits) / len(hits), 6),
        ge4=sum(hit >= 4 for hit in hits),
        ge5=sum(hit >= 5 for hit in hits),
        all_hits=sum(hit == 6 for hit in hits),
    )


def hypergeometric_z(metrics: RegionMetrics, pool_size: int) -> float:
    population = len(RED_UNIVERSE)
    draw_size = 6
    expected = draw_size * pool_size / population
    variance = draw_size * (pool_size / population) * (1.0 - pool_size / population)
    variance *= (population - draw_size) / (population - 1)
    standard_error = sqrt(variance / metrics.periods)
    return round((metrics.average_hits - expected) / standard_error, 4)


def frequency_rank(
    rows: Sequence[Draw], universe: Sequence[int], window: int, *, reverse: bool, field: str
) -> tuple[int, ...]:
    counts = Counter(number for row in rows[-window:] for number in field_values(row, field))
    return tuple(sorted(universe, key=lambda number: ((-counts[number] if reverse else counts[number]), number)))


def omission_rank(rows: Sequence[Draw], universe: Sequence[int], *, field: str) -> tuple[int, ...]:
    last_seen = {number: -1 for number in universe}
    for index, row in enumerate(rows):
        for number in field_values(row, field):
            last_seen[number] = index
    return tuple(sorted(universe, key=lambda number: (last_seen[number], number)))


def field_values(row: Draw, field: str) -> tuple[int, ...]:
    return tuple(row.red) if field == "red" else (row.blue,)


def red_neighbor_rank(rows: Sequence[Draw]) -> tuple[int, ...]:
    previous = rows[-1].red
    hot = frequency_rank(rows, RED_UNIVERSE, 30, reverse=True, field="red")
    score = {number: 0.0 for number in RED_UNIVERSE}
    for anchor in previous:
        for delta, weight in ((0, 1.0), (-1, 0.9), (1, 0.9), (-2, 0.35), (2, 0.35)):
            if anchor + delta in score:
                score[anchor + delta] += weight
    return rank_scores(score, hot)


def blue_neighbor_rank(rows: Sequence[Draw]) -> tuple[int, ...]:
    anchor = rows[-1].blue
    hot = frequency_rank(rows, BLUE_UNIVERSE, 30, reverse=True, field="blue")
    score = {number: max(0.0, 3.0 - abs(number - anchor)) for number in BLUE_UNIVERSE}
    return rank_scores(score, hot)


def red_transition_rank(rows: Sequence[Draw]) -> tuple[int, ...]:
    score = transition_scores(rows, RED_UNIVERSE, field="red")
    return rank_scores(score, frequency_rank(rows, RED_UNIVERSE, 30, reverse=True, field="red"))


def blue_transition_rank(rows: Sequence[Draw]) -> tuple[int, ...]:
    score = transition_scores(rows, BLUE_UNIVERSE, field="blue")
    return rank_scores(score, frequency_rank(rows, BLUE_UNIVERSE, 30, reverse=True, field="blue"))


def transition_scores(rows: Sequence[Draw], universe: Sequence[int], *, field: str) -> dict[int, float]:
    score = {number: 0.0 for number in universe}
    current = set(field_values(rows[-1], field))
    scoped = rows[-241:]
    for previous, following in zip(scoped, scoped[1:]):
        overlap = len(current & set(field_values(previous, field)))
        if not overlap:
            continue
        for number in field_values(following, field):
            score[number] += overlap
    return score


def red_transfer_rank(rows: Sequence[Draw]) -> tuple[int, ...]:
    components = (
        red_neighbor_rank(rows),
        red_transition_rank(rows),
        frequency_rank(rows, RED_UNIVERSE, 30, reverse=True, field="red"),
        frequency_rank(rows, RED_UNIVERSE, 50, reverse=False, field="red"),
    )
    return reciprocal_rank_blend(components, RED_UNIVERSE, (1.0, 1.2, 0.35, 0.2))


def blue_transfer_rank(rows: Sequence[Draw]) -> tuple[int, ...]:
    components = (
        blue_neighbor_rank(rows),
        blue_transition_rank(rows),
        frequency_rank(rows, BLUE_UNIVERSE, 30, reverse=True, field="blue"),
    )
    return reciprocal_rank_blend(components, BLUE_UNIVERSE, (1.0, 1.2, 0.35))


def reciprocal_rank_blend(
    rankings: Sequence[Sequence[int]], universe: Sequence[int], weights: Sequence[float]
) -> tuple[int, ...]:
    score = {number: 0.0 for number in universe}
    for ranking, weight in zip(rankings, weights):
        for index, number in enumerate(ranking):
            score[number] += weight / (index + 1)
    return tuple(sorted(universe, key=lambda number: (-score[number], number)))


def rank_scores(scores: Mapping[int, float], tie_break: Sequence[int]) -> tuple[int, ...]:
    tie = {number: index for index, number in enumerate(tie_break)}
    return tuple(sorted(scores, key=lambda number: (-scores[number], tie[number], number)))


def current_recommendation(
    draws: Sequence[Draw],
    red_rows: Sequence[Mapping[str, object]],
    blue_rows: Sequence[Mapping[str, object]],
    red_rankers: Mapping[str, Ranker],
    blue_rankers: Mapping[str, Ranker],
) -> dict[str, object]:
    red_best = max((row for row in red_rows if row["pool_size"] == 18), key=lambda row: float(row["average_hits"]))
    blue_best = max((row for row in blue_rows if row["pool_size"] == 8), key=lambda row: float(row["hit_rate"]))
    red_name = str(red_best["strategy"])
    if red_name == "rolling_selector":
        red_name = "keno_transfer"
    red_size = 18
    blue_size = 8
    return {
        "after_period": draws[-1].period,
        "red_strategy": red_name,
        "red18": list(red_rankers[red_name](draws)[:red_size]),
        "blue_strategy": str(blue_best["strategy"]),
        "blue8": list(blue_rankers[str(blue_best["strategy"])](draws)[:blue_size]),
        "red_zone_pattern": list(zone_pattern_predictions(draws).get("markov", ())),
        "full_wheel": {
            "red_combinations": comb(red_size, 6),
            "tickets_with_blue8": comb(red_size, 6) * blue_size,
            "stake_with_blue8": comb(red_size, 6) * blue_size * 2,
            "random_jackpot_region_probability": round(
                comb(red_size, 6) / comb(len(RED_UNIVERSE), 6) * blue_size / len(BLUE_UNIVERSE), 8
            ),
        },
    }


def evaluate_zone_patterns(draws: Sequence[Draw]) -> list[dict[str, object]]:
    names = ("global_mode", "previous", "recent_rate", "markov")
    errors = {name: [] for name in names}
    exact = Counter()
    near = Counter()
    for index in range(WARMUP, len(draws)):
        predictions = zone_pattern_predictions(draws[:index])
        actual = zone_pattern(draws[index].red)
        for name in names:
            distance = sum(abs(left - right) for left, right in zip(predictions[name], actual))
            errors[name].append(distance)
            exact[name] += int(distance == 0)
            near[name] += int(distance <= 2)
    return [
        {
            "strategy": name,
            "periods": len(errors[name]),
            "exact": exact[name],
            "exact_rate": round(exact[name] / len(errors[name]), 6),
            "within_one_move": near[name],
            "within_one_move_rate": round(near[name] / len(errors[name]), 6),
            "average_l1_distance": round(sum(errors[name]) / len(errors[name]), 6),
        }
        for name in names
    ]


def zone_pattern_predictions(rows: Sequence[Draw]) -> dict[str, tuple[int, int, int]]:
    patterns = [zone_pattern(row.red) for row in rows]
    global_mode = pattern_mode(patterns)
    previous = patterns[-1]
    recent_rates = [sum(pattern[zone] for pattern in patterns[-30:]) / 30.0 for zone in range(3)]
    recent_rate = min(all_zone_patterns(), key=lambda pattern: (sum(abs(pattern[z] - recent_rates[z]) for z in range(3)), pattern))
    transitions = [following for prior, following in zip(patterns[-241:], patterns[-240:]) if prior == previous]
    return {
        "global_mode": global_mode,
        "previous": previous,
        "recent_rate": recent_rate,
        "markov": pattern_mode(transitions) if transitions else global_mode,
    }


def zone_pattern(numbers: Sequence[int]) -> tuple[int, int, int]:
    counts = [0, 0, 0]
    for number in numbers:
        counts[min((int(number) - 1) // 11, 2)] += 1
    return tuple(counts)


def all_zone_patterns() -> tuple[tuple[int, int, int], ...]:
    return tuple((left, middle, 6 - left - middle) for left in range(7) for middle in range(7 - left))


def pattern_mode(patterns: Sequence[tuple[int, int, int]]) -> tuple[int, int, int]:
    counts = Counter(patterns)
    return max(counts, key=lambda pattern: (counts[pattern], tuple(-value for value in pattern)))
