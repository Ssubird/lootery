"""Digit ranking rules for Stage115 positional fushi optimization."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

DIGITS = tuple(range(10))
FILL_WIDTH = 10
RULE_NAMES = ("hot", "cold", "gap", "recent", "transition", "neighbor", "mirror", "sum_mod")


@dataclass(frozen=True)
class RuleRequest:
    rule: str
    window: int
    position: int


def rank_digits(rows: Sequence[Mapping[str, object]], index: int, request: RuleRequest) -> tuple[int, ...]:
    if index <= 0:
        raise ValueError("digit ranking needs at least one prior draw")
    prior = prior_rows(rows, index, request.window)
    if request.rule == "hot":
        return by_count(prior, request.position, reverse=True)
    if request.rule == "cold":
        return by_count(prior, request.position, reverse=False)
    if request.rule == "gap":
        return by_gap(prior, request.position)
    if request.rule == "recent":
        return recent_distinct(rows[:index], request.position)
    if request.rule == "transition":
        return transition_rank(prior, rows[index - 1], request.position)
    if request.rule == "neighbor":
        return neighbor_rank(prior, rows[index - 1], request.position)
    if request.rule == "mirror":
        return mirror_rank(prior, rows[index - 1], request.position)
    if request.rule == "sum_mod":
        return sum_mod_rank(prior, rows[index - 1], request.position)
    raise ValueError(f"unknown digit rule: {request.rule}")


def prior_rows(rows: Sequence[Mapping[str, object]], index: int, window: int) -> Sequence[Mapping[str, object]]:
    start = max(0, index - window)
    prior = rows[start:index]
    if not prior:
        raise ValueError("empty prior window")
    return prior


def by_count(rows: Sequence[Mapping[str, object]], position: int, *, reverse: bool) -> tuple[int, ...]:
    counts = digit_counts(rows, position)
    if reverse:
        return tuple(sorted(DIGITS, key=lambda digit: (-counts[digit], digit)))
    return tuple(sorted(DIGITS, key=lambda digit: (counts[digit], digit)))


def by_gap(rows: Sequence[Mapping[str, object]], position: int) -> tuple[int, ...]:
    last_seen = {digit: -1 for digit in DIGITS}
    for offset, row in enumerate(rows):
        last_seen[draw_digit(row, position)] = offset
    return tuple(sorted(DIGITS, key=lambda digit: (last_seen[digit], digit)))


def recent_distinct(rows: Sequence[Mapping[str, object]], position: int) -> tuple[int, ...]:
    seen: list[int] = []
    for row in reversed(rows):
        digit = draw_digit(row, position)
        if digit not in seen:
            seen.append(digit)
        if len(seen) == FILL_WIDTH:
            return tuple(seen)
    return fill_digits(seen, by_count(rows, position, reverse=True))


def transition_rank(
    rows: Sequence[Mapping[str, object]],
    previous: Mapping[str, object],
    position: int,
) -> tuple[int, ...]:
    current = draw_digit(previous, position)
    counts = {digit: 0 for digit in DIGITS}
    for before, after in zip(rows, rows[1:], strict=False):
        if draw_digit(before, position) == current:
            counts[draw_digit(after, position)] += 1
    ranked = tuple(sorted(DIGITS, key=lambda digit: (-counts[digit], digit)))
    return fill_digits([digit for digit in ranked if counts[digit] > 0], by_count(rows, position, reverse=True))


def neighbor_rank(
    rows: Sequence[Mapping[str, object]],
    previous: Mapping[str, object],
    position: int,
) -> tuple[int, ...]:
    base = draw_digit(previous, position)
    nearby = [base, (base + 1) % 10, (base - 1) % 10, (base + 2) % 10, (base - 2) % 10]
    return fill_digits(nearby, by_count(rows, position, reverse=True))


def mirror_rank(
    rows: Sequence[Mapping[str, object]],
    previous: Mapping[str, object],
    position: int,
) -> tuple[int, ...]:
    base = draw_digit(previous, position)
    candidates = [base, 9 - base, (base + 5) % 10]
    return fill_digits(candidates, by_count(rows, position, reverse=True))


def sum_mod_rank(
    rows: Sequence[Mapping[str, object]],
    previous: Mapping[str, object],
    position: int,
) -> tuple[int, ...]:
    target = sum(draw_main(previous)) % 10
    counts = {digit: 0 for digit in DIGITS}
    for row in rows:
        if sum(draw_main(row)) % 10 == target:
            counts[draw_digit(row, position)] += 1
    ranked = tuple(sorted(DIGITS, key=lambda digit: (-counts[digit], digit)))
    return fill_digits([digit for digit in ranked if counts[digit] > 0], by_count(rows, position, reverse=True))


def digit_counts(rows: Sequence[Mapping[str, object]], position: int) -> dict[int, int]:
    counts = {digit: 0 for digit in DIGITS}
    for row in rows:
        counts[draw_digit(row, position)] += 1
    return counts


def draw_digit(row: Mapping[str, object], position: int) -> int:
    return int(draw_main(row)[position])


def draw_main(row: Mapping[str, object]) -> tuple[int, int, int]:
    main = row.get("main")
    if not isinstance(main, (list, tuple)) or len(main) != 3:
        raise ValueError(f"digit3 row requires 3 main digits: {row}")
    return tuple(int(digit) for digit in main)


def fill_digits(primary: Sequence[int], fallback: Sequence[int]) -> tuple[int, ...]:
    out: list[int] = []
    for digit in [*primary, *fallback, *DIGITS]:
        value = int(digit)
        if value not in out:
            out.append(value)
        if len(out) == FILL_WIDTH:
            return tuple(out)
    raise ValueError("failed to build full digit ranking")
