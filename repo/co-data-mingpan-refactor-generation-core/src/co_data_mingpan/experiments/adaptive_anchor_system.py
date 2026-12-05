"""Walk-forward adaptive region-anchor system built on focused-anchor rows."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.anchor_pipeline import focused_anchor_model as focused_anchor
from co_data_mingpan.anchor_pipeline.anchor_features import AnchorRow, anchor_band, inside
from co_data_mingpan.data.json_io import write_json

ANCHOR_COUNT = 5
TICKET_SIZE = 6
MIN_TRAIN = 12
HOLDOUT = 12
TOP_CANDIDATES = 18
MIN_DISTANCE = 4
EXPERT_DECAYS = (0.90,)
RELIABILITY_FLOORS = (0.45,)
REPLACEMENT_BUDGETS = (1, 2)
REPLACEMENT_MARGINS = (0.05, 0.10)
OFFSETS = (-1, 0, 1)

EXPERT_FEATURES: Mapping[str, Mapping[str, float]] = {
    "consensus": {
        "line_agree_exact": 1.5, "upstream_source_diversity": 1.0,
        "source_anchor_consensus_exact": 1.2, "fusion_pick_exact": 0.8,
    },
    "recent": {
        "freq_exact_5": 1.0, "freq_exact_10": 0.7,
        "freq_band_5": 1.2, "freq_band_10": 0.8, "prev_band": 0.4,
    },
    "cold": {
        "cold50": 1.0, "band_cold50": 1.2, "cold50_top5": 1.5,
        "band_gap": 0.6, "source_anchor_cold_exact": 0.8,
    },
    "neighbor": {
        "fusion_pick_nei": 1.0, "data_pick_nei": 0.8,
        "residual_pick_nei": 1.1, "upstream_top_nei_score": 0.8,
        "source_anchor_neighbor_nei": 1.0,
    },
    "upstream": {
        "upstream_top_score": 1.0, "upstream_top_rank_decay": 0.8,
        "upstream_main_score": 0.6, "source_anchor_upstream_exact": 1.2,
    },
}
SLOT_ROLES = ("consensus", "recent", "cold", "neighbor", "router")


@dataclass(frozen=True)
class AdaptiveConfig:
    decay: float
    reliability_floor: float
    replacement_budget: int
    replacement_margin: float


@dataclass(frozen=True)
class Selection:
    anchors: tuple[int, ...]
    roles: tuple[str, ...]
    reliability: tuple[float, ...]
    expert_weights: Mapping[str, float]


def run(output_path: Path) -> dict[str, object]:
    context, rows, current = load_rows()
    score_book = {row.period: expert_scores(row) for row in (*rows, current)}
    configs = tuple(
        AdaptiveConfig(decay, floor, budget, margin)
        for decay in EXPERT_DECAYS
        for floor in RELIABILITY_FLOORS
        for budget in REPLACEMENT_BUDGETS
        for margin in REPLACEMENT_MARGINS
    )
    variants = [evaluate_config(rows, config, score_book) for config in configs]
    winner = max(variants, key=development_key)
    selected_config = config_from_row(winner)
    current_view = predict_current(rows, current, selected_config, context.history, score_book)
    baseline_rows = rows[MIN_TRAIN:]
    split = max(1, len(baseline_rows) - HOLDOUT)
    baseline = {
        "development": baseline_summary(baseline_rows[:split]),
        "held_out": baseline_summary(baseline_rows[split:]),
        "all": baseline_summary(baseline_rows),
    }
    payload = {
        "experiment": "adaptive_anchor_system",
        "method": {
            "experts": list(EXPERT_FEATURES),
            "slots": list(SLOT_ROLES),
            "router": "exponentially weighted trailing band accuracy",
            "selection": "role-aware greedy set optimization with reliability rejection",
            "feedback": "zone-conditioned -1/0/+1 offset counts from prior settled rows",
        },
        "scope": {"periods": len(rows) - MIN_TRAIN, "first": rows[MIN_TRAIN].period, "last": rows[-1].period},
        "baseline": baseline,
        "variants": variants,
        "selected_on_development": selected_config.__dict__,
        "current": current_view,
        "verdict": verdict(baseline, winner),
    }
    write_json(output_path, payload)
    return payload


def load_rows() -> tuple[Any, list[AnchorRow], AnchorRow]:
    config = focused_anchor.parse_args([])
    context = focused_anchor.build_context(config)
    periods = focused_anchor.select_periods(context)
    rows = [focused_anchor.build_focused_row(context, period) for period in periods]
    target = focused_anchor.latest_daily_period(config.latest_daily, context.daily_by_period)
    return context, rows, focused_anchor.build_focused_row(context, target)


def evaluate_config(
    rows: Sequence[AnchorRow], config: AdaptiveConfig,
    score_book: Mapping[str, Mapping[str, Mapping[int, float]]],
) -> dict[str, object]:
    evaluated = []
    for index in range(MIN_TRAIN, len(rows)):
        train = rows[:index]
        selection = select_anchors(train, rows[index], config, score_book)
        tickets = build_tickets(train, rows[index], selection, score_book[rows[index].period])
        evaluated.append(evaluate_row(rows[index], selection, tickets))
    split = max(1, len(evaluated) - HOLDOUT)
    return {
        "decay": config.decay,
        "reliability_floor": config.reliability_floor,
        "replacement_budget": config.replacement_budget,
        "replacement_margin": config.replacement_margin,
        "development": summarize(evaluated[:split]),
        "held_out": summarize(evaluated[split:]),
        "all": summarize(evaluated),
        "rows": evaluated,
    }


def select_anchors(
    train: Sequence[AnchorRow], row: AnchorRow, config: AdaptiveConfig,
    score_book: Mapping[str, Mapping[str, Mapping[int, float]]],
) -> Selection:
    scores = score_book[row.period]
    weights = routed_weights(train, config.decay, score_book)
    routed = combine_scores(scores, weights)
    rankings = {name: rank_numbers(values) for name, values in scores.items()}
    rankings["router"] = rank_numbers(routed)
    proposals: list[int] = []
    proposal_roles: list[str] = []
    proposal_reliability: list[float] = []
    for role in SLOT_ROLES:
        candidate = choose_slot(rankings[role], proposals)
        confidence = anchor_reliability(train, candidate, scores, score_book)
        if confidence < config.reliability_floor:
            candidate = choose_slot(rankings["router"], proposals)
            confidence = anchor_reliability(train, candidate, scores, score_book)
        proposals.append(candidate)
        proposal_roles.append(role)
        proposal_reliability.append(confidence)
    return conservative_selection(row, routed, proposals, proposal_roles, proposal_reliability, weights, config)


def conservative_selection(
    row: AnchorRow, routed: Mapping[int, float], proposals: Sequence[int],
    proposal_roles: Sequence[str], proposal_reliability: Sequence[float],
    weights: Mapping[str, float], config: AdaptiveConfig,
) -> Selection:
    selected = list(baseline_anchors(row))
    roles = ["baseline"] * len(selected)
    reliability = [0.5] * len(selected)
    replacements = 0
    for candidate, role, confidence in zip(proposals, proposal_roles, proposal_reliability):
        if replacements >= config.replacement_budget or candidate in selected:
            continue
        replace_index = min(range(len(selected)), key=lambda index: routed[selected[index]])
        advantage = routed[candidate] - routed[selected[replace_index]]
        separated = all(abs(candidate - value) >= MIN_DISTANCE for index, value in enumerate(selected) if index != replace_index)
        if confidence < config.reliability_floor or advantage < config.replacement_margin or not separated:
            continue
        selected[replace_index] = candidate
        roles[replace_index] = role
        reliability[replace_index] = confidence
        replacements += 1
    return Selection(tuple(selected), tuple(roles), tuple(reliability), weights)


def expert_scores(row: AnchorRow) -> dict[str, dict[int, float]]:
    output = {}
    for name, weights in EXPERT_FEATURES.items():
        raw = {
            number: sum(float(row.features[number].get(key, 0.0)) * weight for key, weight in weights.items())
            for number in focused_anchor.number_range()
        }
        output[name] = normalize_scores(raw)
    return output


def routed_weights(
    train: Sequence[AnchorRow], decay: float,
    score_book: Mapping[str, Mapping[str, Mapping[int, float]]],
) -> dict[str, float]:
    quality = {name: 0.25 for name in EXPERT_FEATURES}
    mass = 1.0
    for row in reversed(train):
        actual = set(row.actual or ())
        scores = score_book[row.period]
        for name, values in scores.items():
            anchors = spread_select(rank_numbers(values), 2)
            quality[name] += mass * sum(any(number in actual for number in anchor_band(anchor)) for anchor in anchors)
        mass *= decay
        if mass < 0.02:
            break
    total = sum(quality.values())
    return {name: value / total for name, value in quality.items()}


def combine_scores(
    scores: Mapping[str, Mapping[int, float]], weights: Mapping[str, float]
) -> dict[int, float]:
    return {
        number: sum(weights[name] * scores[name][number] for name in scores)
        for number in focused_anchor.number_range()
    }


def anchor_reliability(
    train: Sequence[AnchorRow], candidate: int, current_scores: Mapping[str, Mapping[int, float]],
    score_book: Mapping[str, Mapping[str, Mapping[int, float]]],
) -> float:
    agreement = sum(candidate in rank_numbers(values)[:TOP_CANDIDATES] for values in current_scores.values())
    successes = 1.0
    observations = 2.0
    for row in train[-20:]:
        scores = score_book[row.period]
        for number in baseline_anchors(row):
            bucket = sum(number in rank_numbers(values)[:TOP_CANDIDATES] for values in scores.values())
            if bucket != agreement:
                continue
            observations += 1.0
            successes += float(any(value in set(row.actual or ()) for value in anchor_band(number)))
    return round(successes / observations, 6)


def build_tickets(
    train: Sequence[AnchorRow], row: AnchorRow, selection: Selection,
    current_scores: Mapping[str, Mapping[int, float]],
) -> dict[str, tuple[int, ...]]:
    routed = combine_scores(current_scores, selection.expert_weights)
    primary = unique(selection.anchors)
    primary.extend(number for number in rank_numbers(routed) if number not in primary)
    primary_ticket = tuple(sorted(primary[:TICKET_SIZE]))
    hedge = [offset_choice(train, anchor, reliability) for anchor, reliability in zip(selection.anchors, selection.reliability)]
    hedge = unique(hedge)
    blocked = set(primary_ticket) | set(hedge)
    hedge.extend(number for number in rank_numbers(routed) if number not in blocked)
    return {"primary": primary_ticket, "hedge": tuple(sorted(hedge[:TICKET_SIZE]))}


def offset_choice(train: Sequence[AnchorRow], anchor: int, reliability: float) -> int:
    if reliability >= RELIABILITY_FLOORS[-1]:
        return anchor
    zone = zone_for(anchor)
    counts = Counter({offset: 1 for offset in OFFSETS})
    for row in train[-20:]:
        actual = set(row.actual or ())
        for old_anchor in baseline_anchors(row):
            if zone_for(old_anchor) != zone:
                continue
            for offset in OFFSETS:
                counts[offset] += int(old_anchor + offset in actual)
    offset = max(OFFSETS, key=lambda value: (counts[value], -abs(value), -value))
    candidate = anchor + offset
    return candidate if inside(candidate) else anchor


def evaluate_row(
    row: AnchorRow, selection: Selection, tickets: Mapping[str, Sequence[int]]
) -> dict[str, object]:
    actual = set(row.actual or ())
    band = {number for anchor in selection.anchors for number in anchor_band(anchor)}
    baseline = baseline_anchors(row)
    baseline_band = {number for anchor in baseline for number in anchor_band(anchor)}
    return {
        "period": row.period,
        "anchors": list(selection.anchors),
        "roles": list(selection.roles),
        "reliability": list(selection.reliability),
        "primary": list(tickets["primary"]),
        "hedge": list(tickets["hedge"]),
        "anchor_exact_hits": len(set(selection.anchors) & actual),
        "band_hits": len(band & actual),
        "primary_hits": len(set(tickets["primary"]) & actual),
        "hedge_hits": len(set(tickets["hedge"]) & actual),
        "union_hits": len((set(tickets["primary"]) | set(tickets["hedge"])) & actual),
        "union_size": len(set(tickets["primary"]) | set(tickets["hedge"])),
        "baseline_anchor_hits": len(set(baseline) & actual),
        "baseline_band_hits": len(baseline_band & actual),
    }


def predict_current(
    rows: Sequence[AnchorRow], current: AnchorRow, config: AdaptiveConfig,
    history: Sequence[tuple[str, frozenset[int], str]],
    score_book: Mapping[str, Mapping[str, Mapping[int, float]]],
) -> dict[str, object]:
    selection = select_anchors(rows, current, config, score_book)
    tickets = build_tickets(rows, current, selection, score_book[current.period])
    return {
        "target_period": current.period,
        "anchors": list(selection.anchors),
        "roles": [{"role": role, "number": number, "reliability": reliability} for role, number, reliability in zip(selection.roles, selection.anchors, selection.reliability)],
        "expert_weights": {name: round(weight, 6) for name, weight in selection.expert_weights.items()},
        "primary_ticket": list(tickets["primary"]),
        "hedge_ticket": list(tickets["hedge"]),
        "primary_copy_text": copy_text(tickets["primary"]),
        "hedge_copy_text": copy_text(tickets["hedge"]),
        "trained_through": history[-1][0],
    }


def baseline_summary(rows: Sequence[AnchorRow]) -> dict[str, object]:
    evaluated = []
    for row in rows:
        anchors = baseline_anchors(row)
        actual = set(row.actual or ())
        band = {number for anchor in anchors for number in anchor_band(anchor)}
        evaluated.append({"anchor_exact_hits": len(set(anchors) & actual), "band_hits": len(band & actual)})
    return summarize(evaluated)


def baseline_anchors(row: AnchorRow) -> tuple[int, ...]:
    return tuple(focused_anchor.choose_by_weights(row, focused_anchor.STATIC_WEIGHTS, ANCHOR_COUNT, focused_anchor.SPREAD_DISTANCE))


def summarize(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    keys = ("anchor_exact_hits", "band_hits", "primary_hits", "hedge_hits", "union_hits")
    result: dict[str, object] = {"n": len(rows)}
    for key in keys:
        values = [int(row[key]) for row in rows if key in row]
        if values:
            result[f"avg_{key}"] = round(sum(values) / len(values), 6)
            result[f"ge3_{key}"] = sum(value >= 3 for value in values)
            result[f"zero_{key}"] = sum(value == 0 for value in values)
    union_sizes = [int(row["union_size"]) for row in rows if "union_size" in row]
    if union_sizes:
        expected = sum(union_sizes) * 0.25 / len(union_sizes)
        result["avg_union_size"] = round(sum(union_sizes) / len(union_sizes), 6)
        result["random_expected_union_hits"] = round(expected, 6)
        result["union_lift_vs_random"] = round(float(result["avg_union_hits"]) - expected, 6)
    return result


def development_key(row: Mapping[str, object]) -> tuple[float, float, float]:
    summary = row["development"]
    return (
        float(summary["avg_band_hits"]),
        float(summary["avg_union_hits"]),
        float(summary["avg_primary_hits"]),
    )


def config_from_row(row: Mapping[str, object]) -> AdaptiveConfig:
    return AdaptiveConfig(
        decay=float(row["decay"]),
        reliability_floor=float(row["reliability_floor"]),
        replacement_budget=int(row["replacement_budget"]),
        replacement_margin=float(row["replacement_margin"]),
    )


def verdict(baseline: Mapping[str, object], winner: Mapping[str, object]) -> dict[str, object]:
    base = baseline["held_out"]
    candidate = winner["held_out"]
    region_delta = float(candidate["avg_band_hits"]) - float(base["avg_band_hits"])
    ticket_lift = float(candidate["union_lift_vs_random"])
    return {
        "anchor_replacement": "accept" if region_delta > 0 else "reject",
        "ticket_portfolio": "accept" if ticket_lift > 0 else "reject",
        "held_out_region_delta": round(region_delta, 6),
        "held_out_ticket_lift_vs_random": round(ticket_lift, 6),
    }


def choose_slot(ranking: Sequence[int], selected: Sequence[int]) -> int:
    return next(number for number in ranking if all(abs(number - old) >= MIN_DISTANCE for old in selected))


def spread_select(ranking: Sequence[int], count: int) -> tuple[int, ...]:
    selected = []
    while len(selected) < count:
        selected.append(choose_slot(ranking, selected))
    return tuple(selected)


def rank_numbers(scores: Mapping[int, float]) -> tuple[int, ...]:
    return tuple(sorted(scores, key=lambda number: (-scores[number], number)))


def normalize_scores(scores: Mapping[int, float]) -> dict[int, float]:
    low, high = min(scores.values()), max(scores.values())
    scale = high - low
    if scale <= 1e-9:
        return {number: 0.0 for number in scores}
    return {number: (value - low) / scale for number, value in scores.items()}


def zone_for(number: int) -> int:
    return min(3, (number - 1) // 20)


def unique(values: Sequence[int]) -> list[int]:
    return list(dict.fromkeys(int(value) for value in values))


def copy_text(values: Sequence[int]) -> str:
    return "-".join(f"{int(number):02d}" for number in sorted(values))
