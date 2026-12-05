"""Multi-split and long-history falsification for the adaptive anchor system."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.data.json_io import read_json, write_json

UNIVERSE = tuple(range(1, 81))
OFFSETS = (-1, 0, 1)
HOLDOUTS = (6, 8, 10, 12)
LONG_WINDOWS = (120, 300, 600)
MIN_HISTORY = 50
SEED = 20260712


def run(adaptive_path: Path, history_path: Path, output_path: Path) -> dict[str, object]:
    adaptive = read_json(adaptive_path)
    draws = history_rows(read_json(history_path))
    payload = {
        "experiment": "adaptive_anchor_robustness",
        "full_fidelity": multi_split_validation(adaptive),
        "long_history_falsification": evaluate_long_windows(draws),
        "interpretation": "Long-history rows use only prior draw statistics; they test the adaptive mechanism, not Stage192 parity.",
    }
    write_json(output_path, payload)
    return payload


def multi_split_validation(payload: Mapping[str, Any]) -> list[dict[str, object]]:
    variants = payload.get("variants") or []
    output = []
    for holdout in HOLDOUTS:
        winner = max(variants, key=lambda row: split_key(row["rows"][:-holdout]))
        rows = winner["rows"][-holdout:]
        candidate = [int(row["band_hits"]) for row in rows]
        baseline = [int(row["baseline_band_hits"]) for row in rows]
        output.append({
            "holdout": holdout,
            "selected": config_view(winner),
            "candidate_band_avg": average(candidate),
            "baseline_band_avg": average(baseline),
            "delta": round(average(candidate) - average(baseline), 6),
            "paired": paired_test(candidate, baseline),
        })
    return output


def split_key(rows: Sequence[Mapping[str, Any]]) -> tuple[float, float, float]:
    return (
        average([int(row["band_hits"]) for row in rows]),
        average([int(row["union_hits"]) for row in rows]),
        average([int(row["primary_hits"]) for row in rows]),
    )


def config_view(row: Mapping[str, Any]) -> dict[str, object]:
    keys = ("decay", "reliability_floor", "replacement_budget", "replacement_margin")
    return {key: row[key] for key in keys}


def history_rows(payload: object) -> tuple[frozenset[int], ...]:
    if not isinstance(payload, list):
        raise TypeError("Keno8 history must be a list")
    ordered = sorted(payload, key=lambda row: int(row["period"]))
    return tuple(frozenset(int(number) for number in row["numbers"]) for row in ordered)


def evaluate_long_windows(draws: Sequence[frozenset[int]]) -> list[dict[str, object]]:
    start = max(MIN_HISTORY, len(draws) - max(LONG_WINDOWS))
    ranking_start = max(MIN_HISTORY, start - 12)
    ranking_book = {index: history_experts(draws[:index]) for index in range(ranking_start, len(draws))}
    records = []
    for index in range(start, len(draws)):
        rankings = ranking_book[index]
        quality = trailing_quality(draws, index, ranking_book)
        anchors = adaptive_history_anchors(rankings, quality)
        baseline = spread_select(rankings["hot20"], 5)
        actual = draws[index]
        adaptive_band = band_union(anchors)
        baseline_band = band_union(baseline)
        records.append((len(adaptive_band & actual), len(baseline_band & actual), len(adaptive_band) * 0.25))
    return [long_window_summary(records[-window:], window) for window in LONG_WINDOWS]


def long_window_summary(records: Sequence[tuple[int, int, float]], window: int) -> dict[str, object]:
    adaptive_hits = [row[0] for row in records]
    baseline_hits = [row[1] for row in records]
    expected = [row[2] for row in records]
    return {
        "window": window,
        "n": len(adaptive_hits),
        "adaptive_band_avg": average(adaptive_hits),
        "hot20_band_avg": average(baseline_hits),
        "random_expected_avg": round(sum(expected) / len(expected), 6),
        "lift_vs_random": round(average(adaptive_hits) - sum(expected) / len(expected), 6),
        "delta_vs_hot20": round(average(adaptive_hits) - average(baseline_hits), 6),
        "paired_vs_hot20": paired_test(adaptive_hits, baseline_hits),
    }


def history_experts(prior: Sequence[frozenset[int]]) -> dict[str, tuple[int, ...]]:
    hot5 = frequency_rank(prior[-5:], reverse=True)
    hot20 = frequency_rank(prior[-20:], reverse=True)
    cold50 = frequency_rank(prior[-50:], reverse=False)
    omission = omission_rank(prior)
    neighbor = previous_neighbor_rank(prior[-1], hot20)
    return {"hot5": hot5, "hot20": hot20, "cold50": cold50, "omission": omission, "neighbor": neighbor}


def adaptive_history_anchors(
    rankings: Mapping[str, Sequence[int]], quality: Mapping[str, float]
) -> tuple[int, ...]:
    ordered_experts = sorted(rankings, key=lambda name: (-quality[name], name))
    selected: list[int] = []
    for name in ordered_experts:
        selected.append(next(number for number in rankings[name] if separated(number, selected)))
    return tuple(selected)


def trailing_quality(
    draws: Sequence[frozenset[int]], index: int,
    ranking_book: Mapping[int, Mapping[str, Sequence[int]]],
) -> dict[str, float]:
    quality = {}
    for expert in ranking_book[index]:
        hits = []
        for old_index in range(max(MIN_HISTORY, index - 12), index):
            anchors = spread_select(ranking_book[old_index][expert], 2)
            hits.append(len(band_union(anchors) & draws[old_index]))
        quality[expert] = average(hits)
    return quality


def frequency_rank(draws: Sequence[frozenset[int]], *, reverse: bool) -> tuple[int, ...]:
    counts = Counter(number for draw in draws for number in draw)
    return tuple(sorted(UNIVERSE, key=lambda number: (-counts[number] if reverse else counts[number], number)))


def omission_rank(draws: Sequence[frozenset[int]]) -> tuple[int, ...]:
    last_seen = {number: -1 for number in UNIVERSE}
    for index, draw in enumerate(draws):
        for number in draw:
            last_seen[number] = index
    return tuple(sorted(UNIVERSE, key=lambda number: (last_seen[number], number)))


def previous_neighbor_rank(previous: frozenset[int], tie_break: Sequence[int]) -> tuple[int, ...]:
    score = Counter(candidate for number in previous for candidate in (number - 1, number + 1) if candidate in UNIVERSE)
    order = {number: index for index, number in enumerate(tie_break)}
    return tuple(sorted(UNIVERSE, key=lambda number: (-score[number], order[number], number)))


def spread_select(ranking: Sequence[int], count: int) -> tuple[int, ...]:
    selected = []
    for number in ranking:
        if separated(number, selected):
            selected.append(number)
        if len(selected) == count:
            break
    return tuple(selected)


def separated(number: int, selected: Sequence[int]) -> bool:
    return all(abs(number - old) >= 4 for old in selected)


def band_union(anchors: Sequence[int]) -> set[int]:
    return {anchor + offset for anchor in anchors for offset in OFFSETS if anchor + offset in UNIVERSE}


def paired_test(candidate: Sequence[int], baseline: Sequence[int], simulations: int = 20_000) -> dict[str, object]:
    differences = [left - right for left, right in zip(candidate, baseline)]
    observed = abs(average(differences))
    rng = random.Random(SEED)
    extreme = 0
    for _ in range(simulations):
        value = average([difference if rng.random() < 0.5 else -difference for difference in differences])
        extreme += int(abs(value) >= observed - 1e-12)
    return {
        "delta": average(differences),
        "wins": sum(value > 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        "p_two_sided": round((extreme + 1) / (simulations + 1), 6),
    }


def average(values: Sequence[int]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0
