"""Stage149: feature-lift pool optimizer for fusion/residual candidates."""

from __future__ import annotations

import itertools
import json
import math
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Mapping, Sequence

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
STAGE145_DIR = ROOT / "experiments" / "stage145_random_space_lab"
STAGE147_DIR = ROOT / "experiments" / "stage147_temporal_rule_stress"
sys.path.insert(0, str(STAGE145_DIR))
sys.path.insert(0, str(STAGE147_DIR))

from rule_selectors import POOL_SIZE, source_rank_score, union_numbers  # noqa: E402

sys.path.remove(str(STAGE147_DIR))
import run as s145  # noqa: E402

DIR = Path(__file__).resolve().parent
RESULT_PATH = DIR / "feature_lift_pool_optimizer.json"
SUMMARY_PATH = DIR / "summary.md"

MAX_NUMBER = 80
LOW_CUTOFF = 40
ZONE_SIZE = 20
TOP_RANK_CUTOFF = 6
MID_RANK_CUTOFF = 12
TICKET_SIZE = 6
TICKET_BUDGET = 6
PAIR_SIZE = 2
MIN_TRAIN_PERIODS = 8
SMOOTH_POSITIVE = 1.0
SMOOTH_TOTAL = 4.0
SOURCE_RANK_WEIGHT = 0.18
LOW_SHRINK_WEIGHT = 0.20
PAIR_WEIGHT = 0.08
TICKET_SCORE_WEIGHT = 1.00
RANDOM_SEED = 2026149
RANDOM_PORTFOLIOS = 2500
GE3 = 3
GE4 = 4
GE5 = 5
ATOM_NAMES = (
    "intersection",
    "low40",
    "previous",
    "prev_previous",
    "recent2",
    "source_top6",
    "source_mid12",
    "fusion_top6",
    "residual_top6",
    "tail_prev_ge3",
    "tail_prev_ge4",
    "neighbor_prev",
    "zone1",
    "zone2",
    "zone3",
    "zone4",
)


@dataclass(frozen=True)
class AtomLift:
    atom: str
    active_count: int
    active_hits: int
    inactive_count: int
    inactive_hits: int
    lift: float


@dataclass(frozen=True)
class CandidateScore:
    number: int
    score: float
    atoms: tuple[str, ...]


def main() -> None:
    cases = s145.load_cases(s145.load_draws())
    if len(cases) <= MIN_TRAIN_PERIODS:
        raise ValueError(f"need more than {MIN_TRAIN_PERIODS} cases, got {len(cases)}")
    walk = walk_forward(cases)
    current = current_payload(cases)
    payload = {
        "stage": "stage149_feature_lift_pool_optimizer",
        "scope": "fusion_and_residual_only",
        "periods": [case.period for case in cases],
        "walk_forward": walk,
        "current": current,
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def walk_forward(cases: list[s145.PeriodCase]) -> dict[str, object]:
    pool_rows = {"lift_top12": [], "lift_low_shrink12": [], "low_intersection12": [], "low12": []}
    ticket_rows = []
    for index in range(MIN_TRAIN_PERIODS, len(cases)):
        train = cases[:index]
        case = cases[index]
        lifts = fit_lifts(train)
        scored = score_candidates(case, lifts)
        pools = build_pools(case, scored)
        for name, pool in pools.items():
            pool_rows[name].append(pool_row(case, name, pool))
        tickets = weighted_tickets(pools["lift_low_shrink12"], scored)
        ticket_rows.append(ticket_row(case, "lift_low_shrink12_weighted6", tickets))
    return {
        "pool_summary": {name: summarize_pool_rows(rows) for name, rows in pool_rows.items()},
        "ticket_summary": summarize_ticket_rows(ticket_rows),
        "ticket_rows": ticket_rows,
    }


def fit_lifts(cases: list[s145.PeriodCase]) -> dict[str, AtomLift]:
    total_count = sum(len(union_numbers(case)) for case in cases)
    total_hits = sum(len(set(union_numbers(case)) & case.actual) for case in cases)
    baseline = smoothed_rate(total_hits, total_count)
    lifts = {}
    for atom in ATOM_NAMES:
        active_count, active_hits = atom_counts(cases, atom, active=True)
        inactive_count, inactive_hits = atom_counts(cases, atom, active=False)
        rate = smoothed_rate(active_hits, active_count)
        lifts[atom] = AtomLift(
            atom=atom,
            active_count=active_count,
            active_hits=active_hits,
            inactive_count=inactive_count,
            inactive_hits=inactive_hits,
            lift=math.log(rate / baseline),
        )
    return lifts


def atom_counts(cases: list[s145.PeriodCase], atom: str, *, active: bool) -> tuple[int, int]:
    count = 0
    hits = 0
    for case in cases:
        for number in union_numbers(case):
            has_atom = atom in number_atoms(case, number)
            if has_atom is active:
                count += 1
                hits += int(number in case.actual)
    return count, hits


def smoothed_rate(hits: int, count: int) -> float:
    return (hits + SMOOTH_POSITIVE) / (count + SMOOTH_TOTAL)


def score_candidates(case: s145.PeriodCase, lifts: Mapping[str, AtomLift]) -> list[CandidateScore]:
    rows = []
    max_rank = max(source_rank_score(case, number) for number in union_numbers(case))
    for number in union_numbers(case):
        atoms = number_atoms(case, number)
        lift_score = sum(lifts[atom].lift for atom in atoms)
        rank_score = source_rank_score(case, number) / max_rank if max_rank else 0.0
        low_shrink = (LOW_CUTOFF + 1 - min(number, LOW_CUTOFF)) / LOW_CUTOFF if number <= LOW_CUTOFF else 0.0
        score = lift_score + rank_score * SOURCE_RANK_WEIGHT + low_shrink * LOW_SHRINK_WEIGHT
        rows.append(CandidateScore(number, score, tuple(sorted(atoms))))
    return sorted(rows, key=lambda row: (-row.score, row.number))


def number_atoms(case: s145.PeriodCase, number: int) -> frozenset[str]:
    atoms = set()
    rank = source_rank_position(case, number)
    add_basic_atoms(case, number, rank, atoms=atoms)
    atoms.add(f"zone{zone_index(number)}")
    return frozenset(atoms)


def add_basic_atoms(case: s145.PeriodCase, number: int, rank: int, *, atoms: set[str]) -> None:
    both = number in case.fusion_pool12 and number in case.residual_pool12
    atoms.update(name for name, active in {
        "intersection": both,
        "low40": number <= LOW_CUTOFF,
        "previous": number in case.previous,
        "prev_previous": number in case.prev_previous,
        "recent2": number in case.previous or number in case.prev_previous,
        "source_top6": rank <= TOP_RANK_CUTOFF,
        "source_mid12": rank <= MID_RANK_CUTOFF,
        "fusion_top6": number in case.fusion_pool12[:TOP_RANK_CUTOFF],
        "residual_top6": number in case.residual_pool12[:TOP_RANK_CUTOFF],
        "tail_prev_ge3": tail_prev_count(case, number) >= GE3,
        "tail_prev_ge4": tail_prev_count(case, number) >= GE4,
        "neighbor_prev": has_neighbor_prev(case, number),
    }.items() if active)


def source_rank_position(case: s145.PeriodCase, number: int) -> int:
    ranked = sorted(union_numbers(case), key=lambda item: (-source_rank_score(case, item), item))
    return ranked.index(number) + 1


def tail_prev_count(case: s145.PeriodCase, number: int) -> int:
    tail = number % 10
    return sum(item % 10 == tail for item in case.previous)


def has_neighbor_prev(case: s145.PeriodCase, number: int) -> bool:
    offsets = (-20, -10, -2, -1, 1, 2, 10, 20)
    return any(1 <= number - offset <= MAX_NUMBER and number - offset in case.previous for offset in offsets)


def zone_index(number: int) -> int:
    return min((number - 1) // ZONE_SIZE + 1, MAX_NUMBER // ZONE_SIZE)


def build_pools(case: s145.PeriodCase, scored: list[CandidateScore]) -> dict[str, tuple[int, ...]]:
    low_intersection = sorted(union_numbers(case), key=lambda number: low_intersection_key(case, number))[:POOL_SIZE]
    return {
        "lift_top12": tuple(row.number for row in scored[:POOL_SIZE]),
        "lift_low_shrink12": low_shrink_pool(scored),
        "low_intersection12": tuple(low_intersection),
        "low12": tuple(sorted(union_numbers(case))[:POOL_SIZE]),
    }


def low_intersection_key(case: s145.PeriodCase, number: int) -> tuple[object, ...]:
    both = number in case.fusion_pool12 and number in case.residual_pool12
    return (not both, number)


def low_shrink_pool(scored: list[CandidateScore]) -> tuple[int, ...]:
    selected = [row.number for row in scored[:POOL_SIZE]]
    low_numbers = [row.number for row in scored if row.number <= LOW_CUTOFF]
    for number in low_numbers[:TOP_RANK_CUTOFF]:
        if number not in selected:
            selected[-1] = number
            selected = sorted(set(selected), key=lambda item: score_lookup(scored)[item], reverse=True)
    return tuple(selected[:POOL_SIZE])


def score_lookup(scored: list[CandidateScore]) -> dict[int, float]:
    return {row.number: row.score for row in scored}


def pool_row(case: s145.PeriodCase, name: str, pool: tuple[int, ...]) -> dict[str, object]:
    hits = len(set(pool) & case.actual)
    union_hits = len(set(union_numbers(case)) & case.actual)
    expected = POOL_SIZE * union_hits / len(union_numbers(case))
    return {
        "period": case.period,
        "pool": name,
        "numbers": list(pool),
        "hits": hits,
        "union_hits": union_hits,
        "expected_union_random": round(expected, 6),
        "excess_vs_union_random": round(hits - expected, 6),
    }


def summarize_pool_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    hits = [int(row["hits"]) for row in rows]
    excess = [float(row["excess_vs_union_random"]) for row in rows]
    return {
        "n": len(rows),
        "avg_hits": round(mean(hits), 4),
        "avg_excess_vs_union_random": round(mean(excess), 4),
        "ge3": sum(hit >= GE3 for hit in hits),
        "ge4": sum(hit >= GE4 for hit in hits),
        "ge5": sum(hit >= GE5 for hit in hits),
        "exact": dict(sorted(Counter(hits).items())),
    }


def weighted_tickets(pool: tuple[int, ...], scored: list[CandidateScore]) -> list[tuple[int, ...]]:
    scores = score_lookup(scored)
    combos = [tuple(combo) for combo in itertools.combinations(pool, TICKET_SIZE)]
    selected: list[tuple[int, ...]] = []
    covered: set[tuple[int, int]] = set()
    while combos and len(selected) < TICKET_BUDGET:
        best = max(combos, key=lambda combo: ticket_key(combo, scores, covered))
        selected.append(best)
        covered.update(itertools.combinations(best, PAIR_SIZE))
        combos.remove(best)
    return selected


def ticket_key(
    combo: tuple[int, ...],
    scores: Mapping[int, float],
    covered: set[tuple[int, int]],
) -> tuple[float, int]:
    score = sum(scores[number] for number in combo) * TICKET_SCORE_WEIGHT
    novelty = sum(pair not in covered for pair in itertools.combinations(combo, PAIR_SIZE))
    return (score + novelty * PAIR_WEIGHT, -sum(combo))


def ticket_row(case: s145.PeriodCase, name: str, tickets: list[tuple[int, ...]]) -> dict[str, object]:
    hits = [len(set(ticket) & case.actual) for ticket in tickets]
    random_baseline = random_ticket_baseline(case, tuple(dict.fromkeys(itertools.chain.from_iterable(tickets))))
    return {
        "period": case.period,
        "name": name,
        "tickets": [list(ticket) for ticket in tickets],
        "max_hits": max(hits),
        "avg_hits": round(mean(hits), 4),
        "random_avg_max_hits": round(random_baseline, 4),
        "lift_vs_random": round(max(hits) - random_baseline, 4),
    }


def random_ticket_baseline(case: s145.PeriodCase, pool: tuple[int, ...]) -> float:
    rng = random.Random(f"{RANDOM_SEED}:{case.period}:{pool}")
    values = []
    for _ in range(RANDOM_PORTFOLIOS):
        tickets = [tuple(rng.sample(pool, TICKET_SIZE)) for _ in range(TICKET_BUDGET)]
        values.append(max(len(set(ticket) & case.actual) for ticket in tickets))
    return mean(values)


def summarize_ticket_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    max_hits = [int(row["max_hits"]) for row in rows]
    lift = [float(row["lift_vs_random"]) for row in rows]
    return {
        "n": len(rows),
        "avg_max_hits": round(mean(max_hits), 4),
        "avg_lift_vs_random": round(mean(lift), 4),
        "ge4": sum(hit >= GE4 for hit in max_hits),
        "ge5": sum(hit >= GE5 for hit in max_hits),
        "exact": dict(sorted(Counter(max_hits).items())),
    }


def current_payload(cases: list[s145.PeriodCase]) -> dict[str, object]:
    current = current_case(cases[-1])
    lifts = fit_lifts(cases)
    scored = score_candidates(current, lifts)
    pools = build_pools(current, scored)
    tickets = weighted_tickets(pools["lift_low_shrink12"], scored)
    return {
        "target": current.period,
        "latest_settled": current.previous_period,
        "atom_lifts": [lift_to_dict(lifts[atom]) for atom in ATOM_NAMES],
        "top_scores": [score_to_dict(row) for row in scored[:POOL_SIZE]],
        "pools": {name: list(pool) for name, pool in pools.items()},
        "tickets": [list(ticket) for ticket in tickets],
    }


def current_case(last_case: s145.PeriodCase) -> s145.PeriodCase:
    current = json.loads((STAGE145_DIR / "random_space_lab.json").read_text(encoding="utf-8"))["current"]
    return s145.PeriodCase(
        period=str(current["target"]["period"]),
        previous_period=str(current["latest_settled"]),
        actual=frozenset(),
        previous=last_case.actual,
        prev_previous=last_case.previous,
        fusion_pick5=tuple(current["selectors"]["fusion_pick5"]),
        fusion_pool12=tuple(current["fusion_pool12"]),
        residual_pick5=tuple(current["selectors"]["residual_pick5"]),
        residual_pool12=tuple(current["residual_pool12"]),
    )


def lift_to_dict(lift: AtomLift) -> dict[str, object]:
    return {
        "atom": lift.atom,
        "active_count": lift.active_count,
        "active_hits": lift.active_hits,
        "inactive_count": lift.inactive_count,
        "inactive_hits": lift.inactive_hits,
        "lift": round(lift.lift, 6),
    }


def score_to_dict(row: CandidateScore) -> dict[str, object]:
    return {"number": row.number, "score": round(row.score, 6), "atoms": list(row.atoms)}


def build_summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage149 - Feature Lift Pool Optimizer", ""]
    lines.extend(pool_summary_lines(payload["walk_forward"]["pool_summary"]))
    lines.extend(ticket_summary_lines(payload["walk_forward"]["ticket_summary"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines) + "\n"


def pool_summary_lines(summary: Mapping[str, object]) -> list[str]:
    lines = ["## Walk-forward Pools", "", "| pool | avg | excess | ge4 | ge5 | exact |", "|---|---:|---:|---:|---:|---|"]
    for name, row in summary.items():
        lines.append(
            f"| {name} | {row['avg_hits']:.3f} | {row['avg_excess_vs_union_random']:.3f} | "
            f"{row['ge4']} | {row['ge5']} | `{row['exact']}` |"
        )
    lines.append("")
    return lines


def ticket_summary_lines(row: Mapping[str, object]) -> list[str]:
    return [
        "## Walk-forward Tickets",
        "",
        f"- avg_max_hits: `{row['avg_max_hits']}`",
        f"- avg_lift_vs_random: `{row['avg_lift_vs_random']}`",
        f"- ge4/ge5: `{row['ge4']}/{row['ge5']}`",
        f"- exact: `{row['exact']}`",
        "",
    ]


def current_lines(current: Mapping[str, object]) -> list[str]:
    pools = current["pools"]
    lines = [
        "## Current",
        "",
        f"- target: `{current['target']}`",
        f"- lift_low_shrink12: `{format_numbers(pools['lift_low_shrink12'])}`",
        f"- lift_top12: `{format_numbers(pools['lift_top12'])}`",
        f"- low_intersection12: `{format_numbers(pools['low_intersection12'])}`",
        "",
        "### Top Atom Lifts",
        "",
    ]
    top_lifts = sorted(current["atom_lifts"], key=lambda row: row["lift"], reverse=True)[:8]
    lines.extend(f"- `{row['atom']}` lift `{row['lift']}` hits `{row['active_hits']}/{row['active_count']}`" for row in top_lifts)
    lines.extend(["", "### Tickets", ""])
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in current["tickets"])
    lines.append("")
    return lines


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
