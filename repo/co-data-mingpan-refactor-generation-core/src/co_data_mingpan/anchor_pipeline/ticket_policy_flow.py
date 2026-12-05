"""User-shaped six-number workflow layered on ticket-policy evidence."""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

NUMBER_MIN = 1
NUMBER_MAX = 80
BASE_TICKET_SIZE = 5
FLOW_TICKET_SIZE = 6
COLD_WINDOW = 50
COLD_LIMIT = 5
SHIFT_COUNT = 4
KILL_RING_DISTANCE = 6
DEV_COUNT = 7

NegativeLoader = Callable[[Path], tuple[str, tuple[int, ...]]]


@dataclass(frozen=True)
class EnrichmentConfig:
    archive_root: Path
    history: Mapping[str, set[int]]
    negative_loader: NegativeLoader


@dataclass(frozen=True)
class Evidence:
    primary: tuple[int, ...]
    anchors: tuple[int, ...]
    fusion_pick5: tuple[int, ...]
    fusion_pool12: tuple[int, ...]
    mingpan_pick5: tuple[int, ...]
    data_pick5: tuple[int, ...]
    data_pool12: tuple[int, ...]
    residual_pick5: tuple[int, ...]
    residual_pool12: tuple[int, ...]


def enrich_rows(
    rows: Sequence[Mapping[str, Any]],
    config: EnrichmentConfig,
) -> list[dict[str, Any]]:
    return [enrich_row(row, config) for row in rows]


def enrich_row(row: Mapping[str, Any], config: EnrichmentConfig) -> dict[str, Any]:
    period = str(row.get("period") or "")
    if not period:
        raise ValueError("ticket-policy flow requires a target period")
    negative_period, negative_pool = config.negative_loader(
        config.archive_root / period / "live_forecast.json"
    )
    if negative_period != period:
        raise ValueError(f"ticket-policy negative-pool target mismatch: {negative_period} != {period}")
    flow = build_user_flow(row, negative_pool, cold_before(config.history, period))
    return {**row, "user_flow": flow}


def build_user_flow(
    row: Mapping[str, Any],
    negative_pool: Sequence[int],
    cold5: Sequence[int],
) -> dict[str, Any]:
    evidence = evidence_from_row(row)
    seed, seed_supplement, seed_reason = build_seed_ticket(evidence, cold5)
    retained = retain_seed(seed, evidence)
    shifts, dropped = build_shifts(seed, retained)
    transformed_body = tuple(sorted([retained, *(item["to"] for item in shifts)]))
    blocked = tuple((*seed, *transformed_body))
    kill_supplement, ring_candidates = select_kill_supplement(blocked, negative_pool, evidence)
    transformed = tuple(sorted((*transformed_body, kill_supplement)))
    actual = {int(number) for number in row.get("actual") or []}
    payload = {
        "strategy": "seed6_retain_anchor_shift4_kill_ring6",
        "seed_ticket": list(seed),
        "seed_copy_text": copy_text(seed),
        "seed_supplement": seed_supplement,
        "seed_supplement_reason": seed_reason,
        "cold50_top5": list(cold5),
        "retained_seed": retained,
        "shifts": shifts,
        "dropped_seed": dropped,
        "negative_pool": list(negative_pool),
        "kill_ring_distance": KILL_RING_DISTANCE,
        "kill_ring_candidates": list(ring_candidates),
        "kill_supplement": kill_supplement,
        "transformed_ticket": list(transformed),
        "transformed_copy_text": copy_text(transformed),
    }
    if actual:
        payload.update(
            {
                "seed_hits": hit_count(seed, actual),
                "seed_hit_numbers": sorted(set(seed) & actual),
                "transformed_hits": hit_count(transformed, actual),
                "transformed_hit_numbers": sorted(set(transformed) & actual),
            }
        )
    return payload


def evidence_from_row(row: Mapping[str, Any]) -> Evidence:
    data_pool = numbers(row.get("data_pool12"), 12, "data pool12")
    mingpan_pool = numbers(row.get("mingpan_pool12"), 12, "mingpan pool12")
    return Evidence(
        primary=numbers(row.get("primary_ticket"), BASE_TICKET_SIZE, "primary ticket"),
        anchors=numbers(row.get("anchors"), 2, "anchors"),
        fusion_pick5=numbers(row.get("fusion_pick5"), 5, "fusion pick5"),
        fusion_pool12=numbers(row.get("fusion_pool12"), 12, "fusion pool12"),
        mingpan_pick5=mingpan_pool[:5],
        data_pick5=data_pool[:5],
        data_pool12=data_pool,
        residual_pick5=numbers(row.get("residual_pick5"), 5, "residual pick5"),
        residual_pool12=numbers(row.get("residual_pool12"), 12, "residual pool12"),
    )


def build_seed_ticket(
    evidence: Evidence,
    cold5: Sequence[int],
) -> tuple[tuple[int, ...], int, str]:
    common = set(evidence.data_pick5) & set(evidence.residual_pick5)
    near_common = [
        number
        for number in cold5
        if any(abs(int(number) - anchor) == 1 for anchor in common)
    ]
    ranked = [*near_common, *(number for number in cold5 if number not in near_common)]
    supplement = next((int(number) for number in ranked if int(number) not in evidence.primary), None)
    if supplement is None:
        raise ValueError("ticket-policy flow found no cold50 supplement outside primary ticket")
    reason = "cold50_neighbor_of_data_residual_consensus" if supplement in near_common else "cold50_first_external"
    return tuple(sorted((*evidence.primary, supplement))), supplement, reason


def retain_seed(seed: Sequence[int], evidence: Evidence) -> int:
    retained = next((anchor for anchor in evidence.anchors if anchor in seed), None)
    if retained is None:
        raise ValueError("ticket-policy flow could not retain a focused anchor")
    return int(retained)


def build_shifts(seed: Sequence[int], retained: int) -> tuple[list[dict[str, int]], int]:
    indexed = [(index, int(number)) for index, number in enumerate(sorted(seed)) if int(number) != retained]
    if len(indexed) != SHIFT_COUNT + 1:
        raise ValueError(f"ticket-policy flow needs {SHIFT_COUNT + 1} non-retained seeds: {indexed}")
    plan = select_shift_plan(indexed, set(int(number) for number in seed))
    if plan is None:
        raise ValueError(f"ticket-policy flow found no valid {SHIFT_COUNT}-shift plan: {indexed}")
    shifts, dropped = plan
    return shifts, dropped


def select_shift_plan(
    indexed: Sequence[tuple[int, int]],
    blocked: set[int],
) -> tuple[list[dict[str, int]], int] | None:
    """Keep the first valid preferred-neighbor plan and drop its omitted seed."""
    for selected in combinations(indexed, SHIFT_COUNT):
        shifts = build_shift_targets(selected, blocked)
        if shifts is None:
            continue
        selected_numbers = {number for _, number in selected}
        dropped = next(number for _, number in indexed if number not in selected_numbers)
        return shifts, dropped
    return None


def build_shift_targets(
    selected: Sequence[tuple[int, int]],
    blocked: set[int],
) -> list[dict[str, int]] | None:
    return choose_shift_targets(selected, set(blocked), ())


def choose_shift_targets(
    selected: Sequence[tuple[int, int]],
    used: set[int],
    shifts: tuple[dict[str, int], ...],
) -> list[dict[str, int]] | None:
    if not selected:
        return list(shifts)
    index, number = selected[0]
    for target in neighbor_candidates(number, index, used):
        shift = {"from": number, "to": target, "offset": target - number}
        result = choose_shift_targets(selected[1:], used | {target}, (*shifts, shift))
        if result is not None:
            return result
    return None


def neighbor_candidates(number: int, index: int, blocked: set[int]) -> tuple[int, ...]:
    preferred = 1 if index % 2 == 0 else -1
    return tuple(
        candidate
        for candidate in (number + preferred, number - preferred)
        if NUMBER_MIN <= candidate <= NUMBER_MAX and candidate not in blocked
    )


def select_kill_supplement(
    blocked_numbers: Sequence[int],
    negative_pool: Sequence[int],
    evidence: Evidence,
) -> tuple[int, tuple[int, ...]]:
    negative = {int(number) for number in negative_pool}
    blocked = negative | set(blocked_numbers)
    candidates = sorted(
        {
            candidate
            for number in negative
            for candidate in (number - KILL_RING_DISTANCE, number + KILL_RING_DISTANCE)
            if NUMBER_MIN <= candidate <= NUMBER_MAX and candidate not in blocked
        }
    )
    if not candidates:
        raise ValueError("ticket-policy flow found no independent kill-ring supplement")
    selected = min(candidates, key=lambda number: (evidence_score(number, evidence), number))
    return selected, tuple(candidates)


def cold_before(history: Mapping[str, set[int]], period: str) -> tuple[int, ...]:
    prior_periods = sorted(
        (key for key in history if int(key) < int(period)),
        key=int,
    )[-COLD_WINDOW:]
    if len(prior_periods) < COLD_WINDOW:
        raise ValueError(f"ticket-policy cold50 needs {COLD_WINDOW} prior periods for {period}")
    counts = Counter(number for key in prior_periods for number in history[key])
    last_seen: dict[int, int] = {}
    for index, key in enumerate(prior_periods):
        for number in history[key]:
            last_seen[int(number)] = index
    ranked = sorted(
        range(NUMBER_MIN, NUMBER_MAX + 1),
        key=lambda number: (
            counts[number],
            -(len(prior_periods) - last_seen.get(number, -1) - 1),
            number,
        ),
    )
    return tuple(ranked[:COLD_LIMIT])


def evidence_score(number: int, evidence: Evidence) -> float:
    return (
        3.0 * rank_decay(number, evidence.residual_pick5)
        + 2.4 * rank_decay(number, evidence.data_pick5)
        + 1.5 * rank_decay(number, evidence.mingpan_pick5)
        + rank_decay(number, evidence.fusion_pick5)
        + 0.8 * rank_decay(number, evidence.residual_pool12)
        + 0.6 * rank_decay(number, evidence.data_pool12)
        + 0.3 * rank_decay(number, evidence.fusion_pool12)
    )


def rank_decay(number: int, ranking: Sequence[int]) -> float:
    if number not in ranking:
        return 0.0
    return (len(ranking) - ranking.index(number)) / float(len(ranking))


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    flows = [row.get("user_flow") or {} for row in rows]
    seed_hits = [int(flow.get("seed_hits") or 0) for flow in flows]
    transformed_hits = [int(flow.get("transformed_hits") or 0) for flow in flows]
    return {
        "strategy": "seed6_retain_anchor_shift4_kill_ring6",
        "n": len(flows),
        "random_expected_hits": FLOW_TICKET_SIZE * 0.25,
        "avg_seed_hits": average(seed_hits),
        "avg_transformed_hits": average(transformed_hits),
        "transformed_lift_vs_random": round(average(transformed_hits) - FLOW_TICKET_SIZE * 0.25, 6),
        "ge3_transformed": sum(value >= 3 for value in transformed_hits),
        "ge4_transformed": sum(value >= 4 for value in transformed_hits),
        "ge5_transformed": sum(value >= 5 for value in transformed_hits),
        "zero_transformed": sum(value == 0 for value in transformed_hits),
        "dev": metrics(transformed_hits[:DEV_COUNT]),
        "held_out": metrics(transformed_hits[DEV_COUNT:]),
        "last6_transformed_hits": transformed_hits[-6:],
    }


def metrics(values: Sequence[int]) -> dict[str, Any]:
    return {
        "n": len(values),
        "avg_hits": average(values),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "zero": sum(value == 0 for value in values),
    }


def numbers(values: Any, size: int, label: str) -> tuple[int, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{label} must be a sequence")
    output = tuple(int(value) for value in values)
    if len(output) != size or len(set(output)) != size:
        raise ValueError(f"{label} needs {size} unique numbers: {output}")
    return output


def hit_count(ticket: Sequence[int], actual: set[int]) -> int:
    return len(set(ticket) & actual)


def average(values: Sequence[int]) -> float:
    return round(statistics.mean(values), 6) if values else 0.0


def copy_text(values: Sequence[int]) -> str:
    return "-".join(f"{int(number):02d}" for number in values)
