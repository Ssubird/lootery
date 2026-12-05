"""Source rankings for Stage119 digit3 cycle/statistical indicator audit."""
from __future__ import annotations

from typing import Mapping, Sequence

from experiments.stage115_digit3_positional_optimizer.rules import DIGITS, RuleRequest, rank_digits
from experiments.stage119_digit3_source_cycle_audit.model import SOURCE_HISTORY, SourceSpec

STAGE115_RULES = frozenset({"hot", "cold", "gap", "recent", "transition", "neighbor", "mirror", "sum_mod"})


def source_specs() -> tuple[SourceSpec, ...]:
    specs: list[SourceSpec] = []
    for window in (30, 60, 120, 365, 720):
        specs.extend(SourceSpec(f"{rule}_w{window}", rule, window) for rule in ("hot", "cold", "gap", "transition", "sum_mod"))
    specs.extend(SourceSpec(f"{rule}_w60", rule, 60) for rule in ("recent", "neighbor", "mirror"))
    specs.extend(
        [
            SourceSpec("trend_hot_30_120", "trend_hot", 120),
            SourceSpec("trend_cold_30_120", "trend_cold", 120),
            SourceSpec("trend_hot_60_365", "trend_hot", 365),
            SourceSpec("trend_cold_60_365", "trend_cold", 365),
        ]
    )
    for mod in (3, 5, 7, 10, 12):
        specs.append(SourceSpec(f"phase_mod{mod}_hot", "phase_hot", SOURCE_HISTORY, mod))
        specs.append(SourceSpec(f"phase_mod{mod}_cold", "phase_cold", SOURCE_HISTORY, mod))
    for window in (120, 365, 720):
        specs.append(SourceSpec(f"prev_sum_mod_w{window}", "prev_sum_mod", window))
        specs.append(SourceSpec(f"prev_span_w{window}", "prev_span", window))
    return tuple(specs)


def source_map() -> dict[str, SourceSpec]:
    return {spec.name: spec for spec in source_specs()}


def rank_source(rows: Sequence[Mapping[str, object]], index: int, position: int, spec: SourceSpec) -> tuple[int, ...]:
    if spec.kind in STAGE115_RULES:
        return rank_digits(rows, index, RuleRequest(rule=spec.kind, window=spec.window, position=position))
    if spec.kind in ("trend_hot", "trend_cold"):
        return trend_rank(rows, index, position, reverse=spec.kind == "trend_hot", long_window=spec.window)
    if spec.kind in ("phase_hot", "phase_cold"):
        return phase_rank(rows, index, position, spec.mod, reverse=spec.kind == "phase_hot")
    if spec.kind == "prev_sum_mod":
        return previous_state_rank(rows, index, position, spec.window, state="sum_mod")
    if spec.kind == "prev_span":
        return previous_state_rank(rows, index, position, spec.window, state="span")
    raise ValueError(f"unknown source kind: {spec.kind}")


def trend_rank(
    rows: Sequence[Mapping[str, object]],
    index: int,
    position: int,
    *,
    reverse: bool,
    long_window: int,
) -> tuple[int, ...]:
    short_window = 30 if long_window == 120 else 60
    short = rate_counts(rows, index, position, short_window)
    long = rate_counts(rows, index, position, long_window)
    scores = {digit: short[digit] - long[digit] for digit in DIGITS}
    return tuple(sorted(DIGITS, key=lambda digit: ((-scores[digit] if reverse else scores[digit]), digit)))


def phase_rank(
    rows: Sequence[Mapping[str, object]],
    index: int,
    position: int,
    mod: int,
    *,
    reverse: bool,
) -> tuple[int, ...]:
    start = max(0, index - SOURCE_HISTORY)
    counts = {digit: 0 for digit in DIGITS}
    for prior_index in range(start, index):
        if prior_index % mod == index % mod:
            counts[draw_digit(rows[prior_index], position)] += 1
    ranked = sorted(DIGITS, key=lambda digit: ((-counts[digit] if reverse else counts[digit]), digit))
    return fill(tuple(d for d in ranked if counts[d] > 0), fallback_by_count(rows, index, position))


def previous_state_rank(
    rows: Sequence[Mapping[str, object]],
    index: int,
    position: int,
    window: int,
    *,
    state: str,
) -> tuple[int, ...]:
    target = state_value(draw_main(rows[index - 1]), state)
    start = max(1, index - window)
    counts = {digit: 0 for digit in DIGITS}
    for current in range(start, index):
        if state_value(draw_main(rows[current - 1]), state) == target:
            counts[draw_digit(rows[current], position)] += 1
    ranked = tuple(sorted(DIGITS, key=lambda digit: (-counts[digit], digit)))
    return fill(tuple(d for d in ranked if counts[d] > 0), fallback_by_count(rows, index, position))


def rate_counts(rows: Sequence[Mapping[str, object]], index: int, position: int, window: int) -> dict[int, float]:
    start = max(0, index - window)
    denom = max(1, index - start)
    counts = {digit: 0.0 for digit in DIGITS}
    for row in rows[start:index]:
        counts[draw_digit(row, position)] += 1.0
    return {digit: counts[digit] / float(denom) for digit in DIGITS}


def fallback_by_count(rows: Sequence[Mapping[str, object]], index: int, position: int) -> tuple[int, ...]:
    counts = rate_counts(rows, index, position, min(SOURCE_HISTORY, index))
    return tuple(sorted(DIGITS, key=lambda digit: (-counts[digit], digit)))


def fill(primary: Sequence[int], fallback: Sequence[int]) -> tuple[int, ...]:
    out: list[int] = []
    for digit in [*primary, *fallback, *DIGITS]:
        if int(digit) not in out:
            out.append(int(digit))
        if len(out) == len(DIGITS):
            return tuple(out)
    raise ValueError("failed to fill digit ranking")


def draw_digit(row: Mapping[str, object], position: int) -> int:
    return int(draw_main(row)[position])


def draw_main(row: Mapping[str, object]) -> tuple[int, int, int]:
    main = row.get("main")
    if not isinstance(main, (list, tuple)) or len(main) != 3:
        raise ValueError(f"digit3 row requires 3 main digits: {row}")
    return tuple(int(digit) for digit in main)


def state_value(draw: Sequence[int], state: str) -> int:
    if state == "sum_mod":
        return sum(int(digit) for digit in draw) % 10
    if state == "span":
        values = [int(digit) for digit in draw]
        return max(values) - min(values)
    raise ValueError(f"unknown previous state: {state}")
