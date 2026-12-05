"""Small pure helpers for xuan5 ticket policy scoring."""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

from co_data_mingpan.evaluation.common import histogram, rate, ratio, sum_float
from co_data_mingpan.evaluation.common import max_drawdown_from_returns

ODD_EVEN_TARGETS = frozenset({2, 3})
ZONE_SIZE = 20
MIN_SPAN = 24
TAIL_REPEAT_LIMIT = 2
TICKET_SIZE = 5


def hit_probabilities_5(probs: Sequence[float]) -> dict[int, float]:
    if len(probs) != TICKET_SIZE:
        raise ValueError("xuan5 probability vector must contain five values")
    dp = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for prob in probs:
        p = min(max(float(prob), 1e-8), 1.0 - 1e-8)
        q = 1.0 - p
        for index in range(TICKET_SIZE, 0, -1):
            dp[index] = dp[index] * q + dp[index - 1] * p
        dp[0] *= q
    return {index: dp[index] for index in range(TICKET_SIZE + 1)}


def unique_fill(*rankings: Sequence[int]) -> tuple[int, ...]:
    values = []
    seen = set()
    for ranking in rankings:
        for number in ranking:
            value = int(number)
            if value not in seen:
                values.append(value)
                seen.add(value)
    return tuple(values)


def rank_position_map(ranking: Sequence[int]) -> dict[int, int]:
    return {int(number): index + 1 for index, number in enumerate(ranking)}


def rank_bin(position: int) -> str:
    if position <= 5:
        return "top5"
    if position <= 12:
        return "top12"
    if position <= 20:
        return "top20"
    return "rest"


def count_in(values: Sequence[int], choices: Sequence[int]) -> int:
    choice_set = {int(number) for number in choices}
    return sum(int(number) in choice_set for number in values)


def zone_score(values: Sequence[int]) -> float:
    counts = Counter((number - 1) // ZONE_SIZE for number in values)
    max_count = max(counts.values(), default=0)
    return 1.0 if max_count <= 2 and len(counts) >= 3 else 0.0


def odd_even_score(values: Sequence[int]) -> float:
    odd_count = sum(number % 2 for number in values)
    return 1.0 if odd_count in ODD_EVEN_TARGETS else 0.0


def span_score(values: Sequence[int]) -> float:
    return 1.0 if max(values) - min(values) >= MIN_SPAN else 0.0


def tail_score(values: Sequence[int]) -> float:
    tails = Counter(number % 10 for number in values)
    return 1.0 if max(tails.values(), default=0) <= TAIL_REPEAT_LIMIT else 0.0


def product(values: Sequence[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def max_drawdown(net_values: Sequence[float]) -> float:
    return max_drawdown_from_returns(net_values)
