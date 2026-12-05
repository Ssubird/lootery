"""Ticket constraints used by reward-guided portfolio sampling."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER


@dataclass(frozen=True)
class TicketConstraints:
    size: int = 8
    min_number: int = KENO8_MIN_NUMBER
    max_number: int = KENO8_MAX_NUMBER
    min_odd: int = 2
    max_odd: int = 6
    zone_size: int = 10
    max_per_zone: int = 3
    max_same_tail: int = 2
    max_consecutive_run: int = 3
    max_overlap_with_existing: int = 5


def normalize_ticket(ticket: Sequence[int]) -> tuple[int, ...]:
    return tuple(sorted(set(int(number) for number in ticket)))


def longest_consecutive_run(values: Sequence[int]) -> int:
    ticket = normalize_ticket(values)
    if not ticket:
        return 0
    best = current = 1
    for left, right in zip(ticket, ticket[1:]):
        if right == left + 1:
            current += 1
            best = max(best, current)
        else:
            current = 1
    return best


def explain_violations(
    ticket: Sequence[int],
    constraints: TicketConstraints | None = None,
    existing_tickets: Sequence[Sequence[int]] = (),
) -> list[str]:
    cfg = constraints or TicketConstraints()
    values = normalize_ticket(ticket)
    issues: list[str] = []
    if len(values) != cfg.size:
        issues.append(f"size={len(values)} expected={cfg.size}")
    bad = [number for number in values if number < cfg.min_number or number > cfg.max_number]
    if bad:
        issues.append(f"out_of_range={bad}")
    odd = sum(number % 2 for number in values)
    if odd < cfg.min_odd or odd > cfg.max_odd:
        issues.append(f"odd_count={odd} allowed={cfg.min_odd}-{cfg.max_odd}")
    zones = Counter((number - 1) // cfg.zone_size for number in values)
    overloaded = {zone: count for zone, count in zones.items() if count > cfg.max_per_zone}
    if overloaded:
        issues.append(f"zone_overload={overloaded}")
    tails = Counter(number % 10 for number in values)
    overloaded_tails = {tail: count for tail, count in tails.items() if count > cfg.max_same_tail}
    if overloaded_tails:
        issues.append(f"tail_overload={overloaded_tails}")
    run = longest_consecutive_run(values)
    if run > cfg.max_consecutive_run:
        issues.append(f"consecutive_run={run} max={cfg.max_consecutive_run}")
    for index, existing in enumerate(existing_tickets):
        overlap = len(set(values) & set(normalize_ticket(existing)))
        if overlap > cfg.max_overlap_with_existing:
            issues.append(f"overlap_with_ticket_{index}={overlap} max={cfg.max_overlap_with_existing}")
    return issues


def is_valid_ticket(
    ticket: Sequence[int],
    constraints: TicketConstraints | None = None,
    existing_tickets: Sequence[Sequence[int]] = (),
) -> bool:
    return not explain_violations(ticket, constraints, existing_tickets)
