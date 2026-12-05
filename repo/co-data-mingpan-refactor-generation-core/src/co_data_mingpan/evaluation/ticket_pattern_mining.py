"""Historical co-occurrence and hub mining for ticket candidate features."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence

DRAW_SIZE = 20
UNIVERSE = 80
EXPECTED_PAIR_RATE = DRAW_SIZE * (DRAW_SIZE - 1) / (UNIVERSE * (UNIVERSE - 1))
EXPECTED_TRIPLE_RATE = (
    DRAW_SIZE
    * (DRAW_SIZE - 1)
    * (DRAW_SIZE - 2)
    / (UNIVERSE * (UNIVERSE - 1) * (UNIVERSE - 2))
)
TICKET_SIZE = 5
HUB_TOP20_THRESHOLD = 30


@dataclass(frozen=True)
class CoOccurrenceTables:
    period_count: int
    single_freq: Mapping[int, int]
    pair_freq: Mapping[tuple[int, int], int]
    triple_freq: Mapping[tuple[int, int, int], int]
    hub_score: Mapping[int, int]
    hot_pair_threshold_lift: float = 1.05

    def pair_lift(self, a: int, b: int) -> float:
        left, right = sorted((int(a), int(b)))
        if self.period_count <= 0:
            return 0.0
        rate = self.pair_freq.get((left, right), 0) / self.period_count
        return rate / EXPECTED_PAIR_RATE if EXPECTED_PAIR_RATE else 0.0

    def triple_lift(self, a: int, b: int, c: int) -> float:
        key = tuple(sorted((int(a), int(b), int(c))))
        if self.period_count <= 0:
            return 0.0
        rate = self.triple_freq.get(key, 0) / self.period_count
        return rate / EXPECTED_TRIPLE_RATE if EXPECTED_TRIPLE_RATE else 0.0


def build_co_occurrence_tables(
    actual_history: Sequence[Sequence[int]],
    *,
    triple_top_k: int = 5000,
    hot_pair_threshold_lift: float = 1.05,
) -> CoOccurrenceTables:
    if not actual_history:
        raise ValueError("actual_history cannot be empty")
    single: Counter[int] = Counter()
    pair: Counter[tuple[int, int]] = Counter()
    triple: Counter[tuple[int, int, int]] = Counter()
    for draw in actual_history:
        nums = normalize_draw(draw)
        single.update(nums)
        pair.update(combinations(nums, 2))
        if triple_top_k > 0 and len(actual_history) >= 60:
            triple.update(combinations(nums, 3))
    period_count = len(actual_history)
    hub = build_hub_scores(pair, period_count, hot_pair_threshold_lift)
    top_triples = dict(triple.most_common(int(triple_top_k))) if triple_top_k > 0 else {}
    return CoOccurrenceTables(
        period_count=period_count,
        single_freq=dict(single),
        pair_freq=dict(pair),
        triple_freq=top_triples,
        hub_score=dict(hub),
        hot_pair_threshold_lift=hot_pair_threshold_lift,
    )


def normalize_draw(draw: Sequence[int]) -> tuple[int, ...]:
    nums = tuple(sorted({int(number) for number in draw}))
    if len(nums) != DRAW_SIZE:
        raise ValueError(f"draw must contain {DRAW_SIZE} unique numbers: {draw}")
    if nums[0] < 1 or nums[-1] > UNIVERSE:
        raise ValueError(f"draw number out of range: {draw}")
    return nums


def build_hub_scores(
    pair_freq: Mapping[tuple[int, int], int],
    period_count: int,
    hot_pair_threshold_lift: float,
) -> Counter[int]:
    hub: Counter[int] = Counter()
    for (a, b), count in pair_freq.items():
        lift = (float(count) / period_count) / EXPECTED_PAIR_RATE
        if lift > hot_pair_threshold_lift:
            hub[int(a)] += 1
            hub[int(b)] += 1
    return hub


def ticket_pattern_features(
    ticket: Sequence[int],
    *,
    tables: CoOccurrenceTables,
    last60_hit4plus_tickets: Sequence[tuple[int, ...]] = (),
) -> dict[str, float]:
    nums = normalize_ticket(ticket)
    pair_lifts = [tables.pair_lift(a, b) for a, b in combinations(nums, 2)]
    triple_lifts = [tables.triple_lift(a, b, c) for a, b, c in combinations(nums, 3)]
    return {
        "pair_strength_sum": float(sum(pair_lifts)),
        "pair_strength_max": float(max(pair_lifts) if pair_lifts else 0.0),
        "pair_strength_min": float(min(pair_lifts) if pair_lifts else 0.0),
        "pair_strength_range": float(pair_range(pair_lifts)),
        "triple_strength_top": float(max(triple_lifts) if triple_lifts else 0.0),
        "hub_top20_count": float(hub_top20_count(nums, tables)),
        "hub_score_sum": float(sum(tables.hub_score.get(number, 0) for number in nums)),
        "pattern_repeat_jaccard_max": float(max_jaccard(nums, last60_hit4plus_tickets)),
    }


def normalize_ticket(ticket: Sequence[int]) -> tuple[int, ...]:
    nums = tuple(sorted(int(number) for number in ticket))
    if len(nums) != TICKET_SIZE or len(set(nums)) != TICKET_SIZE:
        raise ValueError(f"ticket must have {TICKET_SIZE} unique numbers: {ticket}")
    if nums[0] < 1 or nums[-1] > UNIVERSE:
        raise ValueError(f"ticket number out of range: {ticket}")
    return nums


def pair_range(pair_lifts: Sequence[float]) -> float:
    if not pair_lifts:
        return 0.0
    return max(pair_lifts) - min(pair_lifts)


def hub_top20_count(nums: Sequence[int], tables: CoOccurrenceTables) -> int:
    return sum(1 for number in nums if tables.hub_score.get(number, 0) >= HUB_TOP20_THRESHOLD)


def max_jaccard(ticket: Sequence[int], past_tickets: Sequence[tuple[int, ...]]) -> float:
    ticket_set = set(ticket)
    best = 0.0
    for past in past_tickets:
        past_set = set(past)
        if past_set:
            best = max(best, len(ticket_set & past_set) / len(ticket_set | past_set))
    return best
