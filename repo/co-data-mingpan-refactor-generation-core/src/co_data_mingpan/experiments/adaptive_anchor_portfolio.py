"""Strict development/holdout search for a center plus offset ticket pair."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.data.json_io import read_json, write_json

UNIVERSE = tuple(range(1, 81))
HOLDOUT = 12
REPRESENTATIVES = ("center", "gate_0.02", "gate_0.05", "gate_0.10", "logit", "deep_set", "deep_blend")
SUPPLEMENTS = ("hot20", "cold50", "omission", "prev_neighbor")
SEED = 20260712


@dataclass(frozen=True)
class PortfolioConfig:
    representative: str
    center_supplement: str
    offset_supplement: str


def run(deep_path: Path, history_path: Path, output_path: Path) -> dict[str, object]:
    deep = read_json(deep_path)
    history = history_rows(read_json(history_path))
    configs = tuple(
        PortfolioConfig(representative, center_supplement, offset_supplement)
        for representative in REPRESENTATIVES
        for center_supplement in SUPPLEMENTS
        for offset_supplement in SUPPLEMENTS
    )
    variants = [evaluate_config(config, deep["rows"], history) for config in configs]
    winner = max(variants, key=development_key)
    center_control = max((row for row in variants if row["representative"] == "center"), key=development_key)
    current = build_current(config_from_row(winner), deep["current"], history)
    payload = {
        "experiment": "adaptive_anchor_portfolio",
        "objective": "two-ticket union hits minus 0.25 * unique union size",
        "scope": deep.get("scope") or {},
        "selected_on_development": config_view(winner),
        "development": winner["development"],
        "held_out": winner["held_out"],
        "center_control": {
            "selected_on_development": config_view(center_control),
            "held_out": center_control["held_out"],
            "paired_excess": paired_excess(winner["rows"][-HOLDOUT:], center_control["rows"][-HOLDOUT:]),
        },
        "leaderboard": sorted(variants, key=development_key, reverse=True)[:12],
        "current": current,
        "verdict": portfolio_verdict(winner["held_out"]),
    }
    write_json(output_path, payload)
    return payload


def evaluate_config(
    config: PortfolioConfig, rows: Sequence[Mapping[str, Any]],
    history: Mapping[str, frozenset[int]],
) -> dict[str, object]:
    evaluated = []
    periods = sorted(history, key=int)
    period_index = {period: index for index, period in enumerate(periods)}
    for row in rows:
        period = str(row["period"])
        prior = tuple(history[key] for key in periods[:period_index[period]])
        choices = row["choices"]
        center = tuple(int(value) for value in choices["center"])
        offset = tuple(int(value) for value in choices[config.representative])
        tickets = build_pair(config, center, offset, prior)
        evaluated.append(evaluate_pair(period, tickets, row["actual"]))
    split = max(1, len(evaluated) - HOLDOUT)
    return {
        **config.__dict__,
        "development": summarize(evaluated[:split]),
        "held_out": summarize(evaluated[split:]),
        "all": summarize(evaluated),
        "rows": evaluated,
    }


def build_pair(
    config: PortfolioConfig, center: Sequence[int], offset: Sequence[int],
    prior: Sequence[frozenset[int]],
) -> dict[str, tuple[int, ...]]:
    center_ticket = supplement_ticket(center, config.center_supplement, prior, set())
    offset_ticket = supplement_ticket(offset, config.offset_supplement, prior, set(center_ticket))
    return {"center": center_ticket, "offset": offset_ticket}


def supplement_ticket(
    representatives: Sequence[int], method: str, prior: Sequence[frozenset[int]],
    other_ticket: set[int],
) -> tuple[int, ...]:
    selected = list(dict.fromkeys(int(value) for value in representatives))
    ranking = supplement_ranking(method, prior)
    selected.extend(number for number in ranking if number not in selected and number not in other_ticket)
    if len(selected) < 6:
        selected.extend(number for number in ranking if number not in selected)
    return tuple(sorted(selected[:6]))


def supplement_ranking(method: str, prior: Sequence[frozenset[int]]) -> tuple[int, ...]:
    if method == "hot20":
        return frequency_rank(prior[-20:], reverse=True)
    if method == "cold50":
        return frequency_rank(prior[-50:], reverse=False)
    if method == "omission":
        return omission_rank(prior)
    hot = frequency_rank(prior[-20:], reverse=True)
    score = Counter(candidate for number in prior[-1] for candidate in (number - 1, number + 1) if candidate in UNIVERSE)
    hot_index = {number: index for index, number in enumerate(hot)}
    return tuple(sorted(UNIVERSE, key=lambda number: (-score[number], hot_index[number], number)))


def evaluate_pair(
    period: str, tickets: Mapping[str, Sequence[int]], actual_values: Sequence[int]
) -> dict[str, object]:
    actual = set(int(value) for value in actual_values)
    center, offset = set(tickets["center"]), set(tickets["offset"])
    union = center | offset
    return {
        "period": period,
        "center": sorted(center),
        "offset": sorted(offset),
        "center_hits": len(center & actual),
        "offset_hits": len(offset & actual),
        "best_ticket_hits": max(len(center & actual), len(offset & actual)),
        "union_hits": len(union & actual),
        "union_size": len(union),
        "union_excess": len(union & actual) - len(union) * 0.25,
    }


def summarize(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    union_hits = [int(row["union_hits"]) for row in rows]
    union_sizes = [int(row["union_size"]) for row in rows]
    best_hits = [int(row["best_ticket_hits"]) for row in rows]
    excess = [float(row["union_excess"]) for row in rows]
    total_excess = sum(excess)
    total_variance = sum(hypergeometric_variance(size) for size in union_sizes)
    z_score = total_excess / math.sqrt(total_variance) if total_variance > 0 else 0.0
    return {
        "n": len(rows),
        "avg_union_hits": average(union_hits),
        "avg_union_size": average(union_sizes),
        "random_expected_union_hits": round(average(union_sizes) * 0.25, 6),
        "avg_union_excess": round(sum(excess) / len(excess), 6),
        "z_vs_random": round(z_score, 6),
        "p_vs_random_two_sided": round(math.erfc(abs(z_score) / math.sqrt(2.0)), 6),
        "avg_best_ticket_hits": average(best_hits),
        "ge3_any_ticket": sum(value >= 3 for value in best_hits),
        "ge4_any_ticket": sum(value >= 4 for value in best_hits),
        "zero_union": sum(value == 0 for value in union_hits),
        "last_hits": [{"period": row["period"], "best": row["best_ticket_hits"], "union": row["union_hits"]} for row in rows[-6:]],
    }


def development_key(row: Mapping[str, object]) -> tuple[float, float, int, int]:
    summary = row["development"]
    return (
        float(summary["avg_union_excess"]),
        float(summary["avg_best_ticket_hits"]),
        int(summary["ge3_any_ticket"]),
        -int(summary["zero_union"]),
    )


def build_current(
    config: PortfolioConfig, current: Mapping[str, Any],
    history: Mapping[str, frozenset[int]],
) -> dict[str, object]:
    periods = sorted(history, key=int)
    prior = tuple(history[period] for period in periods)
    choices = current["choices"]
    pair = build_pair(config, choices["center"], choices[config.representative], prior)
    return {
        "target_period": current["target_period"],
        "center_ticket": list(pair["center"]),
        "offset_ticket": list(pair["offset"]),
        "center_copy_text": copy_text(pair["center"]),
        "offset_copy_text": copy_text(pair["offset"]),
    }


def portfolio_verdict(held_out: Mapping[str, object]) -> str:
    return "candidate" if float(held_out["avg_union_excess"]) > 0 and float(held_out["p_vs_random_two_sided"]) < 0.1 else "observe"


def hypergeometric_variance(sample_size: int) -> float:
    probability = 0.25
    return sample_size * probability * (1.0 - probability) * (80 - sample_size) / 79.0


def paired_excess(
    candidate: Sequence[Mapping[str, object]], control: Sequence[Mapping[str, object]],
    simulations: int = 20_000,
) -> dict[str, object]:
    differences = [float(left["union_excess"]) - float(right["union_excess"]) for left, right in zip(candidate, control)]
    observed = abs(sum(differences) / len(differences))
    rng = random.Random(SEED)
    extreme = 0
    for _ in range(simulations):
        randomized = sum(value if rng.random() < 0.5 else -value for value in differences) / len(differences)
        extreme += int(abs(randomized) >= observed - 1e-12)
    return {
        "mean_delta": round(sum(differences) / len(differences), 6),
        "wins": sum(value > 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        "p_two_sided": round((extreme + 1) / (simulations + 1), 6),
    }


def config_view(row: Mapping[str, Any]) -> dict[str, object]:
    return {key: row[key] for key in ("representative", "center_supplement", "offset_supplement")}


def config_from_row(row: Mapping[str, Any]) -> PortfolioConfig:
    return PortfolioConfig(str(row["representative"]), str(row["center_supplement"]), str(row["offset_supplement"]))


def history_rows(payload: object) -> dict[str, frozenset[int]]:
    if not isinstance(payload, list):
        raise TypeError("Keno8 history must be a list")
    return {str(row["period"]): frozenset(int(value) for value in row["numbers"]) for row in payload}


def frequency_rank(draws: Sequence[frozenset[int]], *, reverse: bool) -> tuple[int, ...]:
    counts = Counter(number for draw in draws for number in draw)
    return tuple(sorted(UNIVERSE, key=lambda number: (-counts[number] if reverse else counts[number], number)))


def omission_rank(draws: Sequence[frozenset[int]]) -> tuple[int, ...]:
    last_seen = {number: -1 for number in UNIVERSE}
    for index, draw in enumerate(draws):
        for number in draw:
            last_seen[number] = index
    return tuple(sorted(UNIVERSE, key=lambda number: (last_seen[number], number)))


def average(values: Sequence[int]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def copy_text(values: Sequence[int]) -> str:
    return "-".join(f"{int(number):02d}" for number in sorted(values))
