"""Ranking and pool builders for Stage119."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from co_data_mingpan.multi_lottery.specs import LotterySpec
from experiments.stage119_multi_play_adaptive_prediction.model import DIGIT_RULES

DIGITS = tuple(range(10))


@dataclass(frozen=True)
class ZoneRankRequest:
    spec: LotterySpec
    zone: str
    size: int
    rule: str
    window: int


@dataclass(frozen=True)
class DigitPoolRequest:
    widths: tuple[int, ...]
    rules: tuple[str, ...]
    window: int


@dataclass(frozen=True)
class GroupDigitRequest:
    size: int
    rule: str
    window: int


def ranked_zone_pool(
    rows: Sequence[Mapping[str, Any]],
    index: int,
    request: ZoneRankRequest,
) -> list[int]:
    zone_spec = next(item for item in request.spec.zones if item.name == request.zone)
    prior = rows[max(0, index - request.window):index]
    if not prior:
        raise ValueError("empty prior rows")
    ranked = rank_zone_numbers(prior, rows[index - 1], request)
    return fill_numbers(ranked, low=zone_spec.low, high=zone_spec.high, size=request.size)


def rank_zone_numbers(
    prior: Sequence[Mapping[str, Any]],
    previous: Mapping[str, Any],
    request: ZoneRankRequest,
) -> list[int]:
    zone_spec = next(item for item in request.spec.zones if item.name == request.zone)
    universe = list(range(zone_spec.low, zone_spec.high + 1))
    counts = {number: 0 for number in universe}
    last_seen = {number: -1 for number in universe}
    for offset, row in enumerate(prior):
        for number in zone_numbers(request.spec, row, request.zone):
            counts[number] += 1
            last_seen[number] = offset
    if request.rule == "hot":
        return sorted(universe, key=lambda number: (-counts[number], number))
    if request.rule == "cold":
        return sorted(universe, key=lambda number: (counts[number], number))
    if request.rule == "gap":
        return sorted(universe, key=lambda number: (last_seen[number], number))
    if request.rule == "recent":
        return recent_zone_numbers(prior, request.spec, request.zone)
    if request.rule == "neighbor":
        return neighbor_numbers(zone_numbers(request.spec, previous, request.zone), universe, counts)
    if request.rule == "mirror":
        return mirror_numbers(zone_numbers(request.spec, previous, request.zone), universe, counts)
    if request.rule == "pair":
        return pair_numbers(prior, previous, request)
    raise ValueError(f"unknown set rule: {request.rule}")


def zone_numbers(spec: LotterySpec, row: Mapping[str, Any], zone: str) -> list[int]:
    if zone == spec.main_zone.name:
        return [int(number) for number in row.get("main") or []]
    if row.get("back") is not None:
        return [int(number) for number in row.get("back") or []]
    special = row.get("special")
    return [int(special)] if special is not None else []


def digit_position_pools(
    rows: Sequence[Mapping[str, Any]],
    index: int,
    request: DigitPoolRequest,
) -> list[list[int]]:
    return [
        digit_rank(rows, index, position, rule=rule, window=request.window)[: int(width)]
        for position, (rule, width) in enumerate(zip(request.rules, request.widths, strict=True))
    ]


def digit_rank(
    rows: Sequence[Mapping[str, Any]],
    index: int,
    position: int,
    *,
    rule: str,
    window: int,
) -> list[int]:
    prior = rows[max(0, index - window):index]
    if not prior:
        raise ValueError("empty digit prior")
    counts = {digit: 0 for digit in DIGITS}
    last_seen = {digit: -1 for digit in DIGITS}
    for offset, row in enumerate(prior):
        digit = int(row["main"][position])
        counts[digit] += 1
        last_seen[digit] = offset
    previous = rows[index - 1]
    if rule == "hot":
        return sorted(DIGITS, key=lambda digit: (-counts[digit], digit))
    if rule == "cold":
        return sorted(DIGITS, key=lambda digit: (counts[digit], digit))
    if rule == "gap":
        return sorted(DIGITS, key=lambda digit: (last_seen[digit], digit))
    if rule == "recent":
        return recent_digits(rows[:index], position)
    if rule == "transition":
        return transition_digits(prior, base=int(previous["main"][position]), position=position, counts=counts)
    if rule == "neighbor":
        base = int(previous["main"][position])
        return fill_digits([base, (base + 1) % 10, (base - 1) % 10], counts)
    if rule == "mirror":
        base = int(previous["main"][position])
        return fill_digits([base, 9 - base, (base + 5) % 10], counts)
    if rule == "sum_mod":
        return sum_mod_digits(prior, previous, position=position, counts=counts)
    raise ValueError(f"unknown digit rule: {rule}")


def group_digit_pool(
    rows: Sequence[Mapping[str, Any]],
    index: int,
    request: GroupDigitRequest,
) -> list[int]:
    return group_digit_rank(rows, index, rule=request.rule, window=request.window)[: request.size]


def group_digit_rank(
    rows: Sequence[Mapping[str, Any]],
    index: int,
    *,
    rule: str,
    window: int,
) -> list[int]:
    prior = rows[max(0, index - window):index]
    counts = {digit: 0 for digit in DIGITS}
    for row in prior:
        for digit in row["main"]:
            counts[int(digit)] += 1
    if rule in ("hot", "sum_mod", "transition"):
        return sorted(DIGITS, key=lambda digit: (-counts[digit], digit))
    if rule == "cold":
        return sorted(DIGITS, key=lambda digit: (counts[digit], digit))
    if rule == "gap":
        return group_gap_rank(prior)
    if rule == "recent":
        return recent_group_digits(rows[:index])
    if rule == "neighbor":
        return fill_digits([int(digit) for digit in rows[index - 1]["main"]], counts)
    if rule == "mirror":
        return fill_digits([9 - int(digit) for digit in rows[index - 1]["main"]], counts)
    raise ValueError(f"unknown group digit rule: {rule}")


def pool_text(pool: Sequence[int]) -> str:
    sep = "" if all(0 <= int(value) <= 9 for value in pool) else ","
    return sep.join(str(value).zfill(2) if sep else str(value) for value in pool)


def pair_numbers(
    prior: Sequence[Mapping[str, Any]],
    previous: Mapping[str, Any],
    request: ZoneRankRequest,
) -> list[int]:
    base = set(zone_numbers(request.spec, previous, request.zone))
    counts = {number: 0 for number in range(next(item for item in request.spec.zones if item.name == request.zone).low, next(item for item in request.spec.zones if item.name == request.zone).high + 1)}
    scores = {number: 0 for number in counts}
    for row in prior:
        nums = set(zone_numbers(request.spec, row, request.zone))
        if nums & base:
            for number in nums:
                scores[number] += 1
        for number in nums:
            counts[number] += 1
    return sorted(scores, key=lambda number: (-scores[number], -counts[number], number))


def recent_zone_numbers(prior: Sequence[Mapping[str, Any]], spec: LotterySpec, zone: str) -> list[int]:
    seen: list[int] = []
    for row in reversed(prior):
        for number in zone_numbers(spec, row, zone):
            if number not in seen:
                seen.append(number)
    return seen


def neighbor_numbers(base: Sequence[int], universe: Sequence[int], counts: Mapping[int, int]) -> list[int]:
    values = []
    for number in base:
        values.extend([number, number - 1, number + 1])
    return fill_numbers(values + sorted(universe, key=lambda item: (-counts[item], item)), low=min(universe), high=max(universe), size=len(universe))


def mirror_numbers(base: Sequence[int], universe: Sequence[int], counts: Mapping[int, int]) -> list[int]:
    low, high = min(universe), max(universe)
    values = [low + high - number for number in base]
    return fill_numbers(values + sorted(universe, key=lambda item: (-counts[item], item)), low=low, high=high, size=len(universe))


def fill_numbers(primary: Sequence[int], *, low: int, high: int, size: int) -> list[int]:
    out: list[int] = []
    for number in [*primary, *range(low, high + 1)]:
        value = int(number)
        if low <= value <= high and value not in out:
            out.append(value)
        if len(out) >= size:
            return out
    raise ValueError(f"failed to fill pool size={size}")


def recent_digits(rows: Sequence[Mapping[str, Any]], position: int) -> list[int]:
    seen: list[int] = []
    for row in reversed(rows):
        digit = int(row["main"][position])
        if digit not in seen:
            seen.append(digit)
    return fill_digits(seen, {digit: 0 for digit in DIGITS})


def transition_digits(
    prior: Sequence[Mapping[str, Any]],
    *,
    base: int,
    position: int,
    counts: Mapping[int, int],
) -> list[int]:
    scores = {digit: 0 for digit in DIGITS}
    for before, after in zip(prior, prior[1:], strict=False):
        if int(before["main"][position]) == base:
            scores[int(after["main"][position])] += 1
    return fill_digits(sorted(DIGITS, key=lambda digit: (-scores[digit], digit)), counts)


def sum_mod_digits(
    prior: Sequence[Mapping[str, Any]],
    previous: Mapping[str, Any],
    *,
    position: int,
    counts: Mapping[int, int],
) -> list[int]:
    target = sum(int(digit) for digit in previous["main"]) % 10
    scores = {digit: 0 for digit in DIGITS}
    for row in prior:
        if sum(int(digit) for digit in row["main"]) % 10 == target:
            scores[int(row["main"][position])] += 1
    return fill_digits(sorted(DIGITS, key=lambda digit: (-scores[digit], digit)), counts)


def fill_digits(primary: Sequence[int], counts: Mapping[int, int]) -> list[int]:
    out: list[int] = []
    for digit in [*primary, *sorted(DIGITS, key=lambda item: (-counts[item], item)), *DIGITS]:
        value = int(digit)
        if value not in out:
            out.append(value)
        if len(out) == len(DIGITS):
            return out
    raise ValueError("failed to fill digit ranking")


def group_gap_rank(prior: Sequence[Mapping[str, Any]]) -> list[int]:
    last_seen = {digit: -1 for digit in DIGITS}
    for offset, row in enumerate(prior):
        for digit in row["main"]:
            last_seen[int(digit)] = offset
    return sorted(DIGITS, key=lambda digit: (last_seen[digit], digit))


def recent_group_digits(rows: Sequence[Mapping[str, Any]]) -> list[int]:
    seen: list[int] = []
    for row in reversed(rows):
        for digit in row["main"]:
            value = int(digit)
            if value not in seen:
                seen.append(value)
    return fill_digits(seen, {digit: 0 for digit in DIGITS})


def known_digit_rules() -> tuple[str, ...]:
    return DIGIT_RULES
