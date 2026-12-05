"""Stage146: stricter random-space deep dive for fusion/residual pools."""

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
from typing import Callable, Mapping, Sequence

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
STAGE145_DIR = ROOT / "experiments" / "stage145_random_space_lab"
sys.path.insert(0, str(STAGE145_DIR))

import run as s145  # noqa: E402

DIR = Path(__file__).resolve().parent
RESULT_PATH = DIR / "random_space_deepdive.json"
SUMMARY_PATH = DIR / "summary.md"

RANDOM_SEED = 2026146
PERMUTATIONS = 2000
PORTFOLIO_TRIALS = 3000
MIN_SUPPORT = 3
REGIME_DEPTH = 3
GE_TARGET = 8
POOL_SIZE = 12
TICKET_SIZE = 6
TICKET_BUDGET = 6


@dataclass(frozen=True)
class Predicate:
    name: str
    test: Callable[[Mapping[str, float]], bool]


@dataclass(frozen=True)
class Selector:
    name: str
    weights: Mapping[str, float]


def main() -> None:
    cases = s145.load_cases(s145.load_draws())
    regimes = all_regime_results(cases)
    corrected = permutation_correction(cases, regimes)
    selectors = selector_grid()
    loo = leave_one_out_selectors(cases, selectors)
    low_audit = low_number_audit(cases)
    portfolios = portfolio_audit(cases, loo["predictions"])
    current = current_decision(cases, loo["winner"])
    payload = {
        "stage": "stage146_random_space_deepdive",
        "scope": "fusion_and_residual_only",
        "periods": [case.period for case in cases],
        "regime_correction": corrected,
        "selector_loo": loo,
        "low_number_audit": low_audit,
        "portfolio_audit": portfolios,
        "current": current,
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def predicates() -> tuple[Predicate, ...]:
    return (
        Predicate("union_size_ge23", lambda f: f["union_size"] >= 23),
        Predicate("union_size_le20", lambda f: f["union_size"] <= 20),
        Predicate("intersection_ge4", lambda f: f["intersection_size"] >= 4),
        Predicate("intersection_ge6", lambda f: f["intersection_size"] >= 6),
        Predicate("union_prev_ge7", lambda f: f["union_prev_overlap"] >= 7),
        Predicate("residual_prev_ge6", lambda f: f["residual_prev_overlap"] >= 6),
        Predicate("fusion_prev_ge4", lambda f: f["fusion_prev_overlap"] >= 4),
        Predicate("prev_repeat_ge6", lambda f: f["prev_repeat"] >= 6),
        Predicate("line_jaccard_ge30", lambda f: f["line_jaccard"] >= 0.30),
        Predicate("line_jaccard_ge40", lambda f: f["line_jaccard"] >= 0.40),
        Predicate("union_prev_ratio_ge35", lambda f: f["union_prev_ratio"] >= 0.35),
    )


def feature(case: s145.PeriodCase) -> dict[str, float]:
    base = s145.regime_features(case)
    union = set(s145.union_pool(case))
    base["union_prev_ratio"] = len(union & case.previous) / len(union) if union else 0.0
    return base


def all_regime_results(cases: list[s145.PeriodCase]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    preds = predicates()
    for depth in range(1, REGIME_DEPTH + 1):
        for combo in itertools.combinations(preds, depth):
            row = regime_result(cases, combo, [case.actual for case in cases])
            if row["support"] >= MIN_SUPPORT:
                rows.append(row)
    rows.sort(key=lambda row: (-row["score"], -row["ge_count"], -row["support"], row["rule"]))
    return rows


def regime_result(
    cases: list[s145.PeriodCase],
    combo: tuple[Predicate, ...],
    actuals: Sequence[frozenset[int]],
) -> dict[str, object]:
    selected: list[tuple[s145.PeriodCase, frozenset[int]]] = []
    for case, actual in zip(cases, actuals):
        if all(predicate.test(feature(case)) for predicate in combo):
            selected.append((case, actual))
    rule = " + ".join(predicate.name for predicate in combo)
    if not selected:
        return {"rule": rule, "support": 0, "score": -999.0}
    hits = [len(set(s145.union_pool(case)) & actual) for case, actual in selected]
    expected = [s145.expected_hits(len(s145.union_pool(case))) for case, _actual in selected]
    excess = mean(hit - exp for hit, exp in zip(hits, expected))
    ge_count = sum(hit >= GE_TARGET for hit in hits)
    score = excess + ge_count * 0.7 + len(selected) * 0.02
    return {
        "rule": rule,
        "support": len(selected),
        "periods": [case.period for case, _actual in selected],
        "avg_hits": round(mean(hits), 4),
        "avg_expected": round(mean(expected), 4),
        "avg_excess": round(excess, 4),
        "ge_count": ge_count,
        "ge_rate": round(ge_count / len(selected), 4),
        "score": round(score, 6),
    }


def permutation_correction(cases: list[s145.PeriodCase], regimes: list[dict[str, object]]) -> dict[str, object]:
    rng = random.Random(RANDOM_SEED)
    observed = regimes[0]
    actuals = [case.actual for case in cases]
    null_scores: list[float] = []
    null_ge_counts: list[int] = []
    combos = regime_combos()
    for _ in range(PERMUTATIONS):
        shuffled = actuals[:]
        rng.shuffle(shuffled)
        best = best_regime_under_actuals(cases, combos, shuffled)
        null_scores.append(float(best["score"]))
        null_ge_counts.append(int(best["ge_count"]))
    return {
        "permutations": PERMUTATIONS,
        "observed_best": observed,
        "score_p_max": round(mean(score >= float(observed["score"]) for score in null_scores), 6),
        "ge_count_p_max": round(mean(count >= int(observed["ge_count"]) for count in null_ge_counts), 6),
        "null_score_quantiles": quantiles(null_scores),
        "null_ge_count_exact": dict(sorted(Counter(null_ge_counts).items())),
    }


def regime_combos() -> list[tuple[Predicate, ...]]:
    combos: list[tuple[Predicate, ...]] = []
    preds = predicates()
    for depth in range(1, REGIME_DEPTH + 1):
        combos.extend(itertools.combinations(preds, depth))
    return combos


def best_regime_under_actuals(
    cases: list[s145.PeriodCase],
    combos: list[tuple[Predicate, ...]],
    actuals: Sequence[frozenset[int]],
) -> dict[str, object]:
    rows = [regime_result(cases, combo, actuals) for combo in combos]
    rows = [row for row in rows if row["support"] >= MIN_SUPPORT]
    return max(rows, key=lambda row: (row["score"], row["ge_count"], row["support"]))


def quantiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {name: round(ordered[min(int(q * (len(ordered) - 1)), len(ordered) - 1)], 6) for name, q in {"p50": 0.5, "p90": 0.9, "p95": 0.95, "p99": 0.99}.items()}


def selector_grid() -> list[Selector]:
    rows: list[Selector] = []
    for inter in (0.0, 1.0, 2.0, 3.0):
        for prev in (0.0, 0.8, 1.6):
            for rank in (0.0, 0.15, 0.3):
                for hot in (0.0, 0.5):
                    weights = {"intersection": inter, "previous": prev, "rank": rank, "hot5": hot}
                    rows.append(Selector(selector_name(weights), weights))
    rows.append(Selector("explicit_low_number", {"low_number": 1.0}))
    rows.append(Selector("explicit_high_number", {"low_number": -1.0}))
    return rows


def selector_name(weights: Mapping[str, float]) -> str:
    if all(value == 0 for value in weights.values()):
        return "implicit_low_number_tiebreak"
    return "_".join(f"{key}{value:g}" for key, value in weights.items())


def leave_one_out_selectors(cases: list[s145.PeriodCase], selectors: list[Selector]) -> dict[str, object]:
    predictions = []
    winners = []
    for index, case in enumerate(cases):
        train = cases[:index] + cases[index + 1 :]
        winner = max(selectors, key=lambda selector: selector_train_score(selector, train))
        winners.append(winner.name)
        numbers = select_numbers(case, winner, POOL_SIZE)
        predictions.append(selector_prediction(case, winner, numbers))
    winner_name = Counter(winners).most_common(1)[0][0]
    return {
        "winner_frequency": dict(Counter(winners).most_common()),
        "winner": winner_name,
        "predictions": predictions,
        "summary": prediction_summary(predictions),
    }


def selector_train_score(selector: Selector, cases: list[s145.PeriodCase]) -> float:
    rows = [selector_prediction(case, selector, select_numbers(case, selector, POOL_SIZE)) for case in cases]
    return mean(row["excess_vs_union_random"] for row in rows) + sum(row["hits"] >= 4 for row in rows) * 0.08


def select_numbers(case: s145.PeriodCase, selector: Selector, size: int) -> tuple[int, ...]:
    union = set(s145.union_pool(case))
    return tuple(sorted(union, key=lambda number: number_score_key(case, selector, number))[:size])


def number_score_key(case: s145.PeriodCase, selector: Selector, number: int) -> tuple[float, int]:
    scores = number_features(case, number)
    score = sum(selector.weights[key] * scores[key] for key in selector.weights)
    return (-score, number)


def number_features(case: s145.PeriodCase, number: int) -> dict[str, float]:
    intersection = number in set(case.fusion_pool12) and number in set(case.residual_pool12)
    return {
        "intersection": float(intersection),
        "previous": float(number in case.previous),
        "rank": source_rank_score(case, number),
        "hot5": recent_count(case, number, 5),
        "low_number": -float(number),
    }


def source_rank_score(case: s145.PeriodCase, number: int) -> float:
    score = 0.0
    if number in case.fusion_pool12:
        score += POOL_SIZE + 1 - case.fusion_pool12.index(number)
    if number in case.residual_pool12:
        score += POOL_SIZE + 1 - case.residual_pool12.index(number)
    return score


def recent_count(case: s145.PeriodCase, number: int, _window: int) -> float:
    return float(number in case.previous) + float(number in case.prev_previous)


def selector_prediction(case: s145.PeriodCase, selector: Selector, numbers: tuple[int, ...]) -> dict[str, object]:
    hits = len(set(numbers) & case.actual)
    expected_union = len(numbers) * s145.union_hits(case) / len(s145.union_pool(case))
    return {
        "period": case.period,
        "selector": selector.name,
        "numbers": list(numbers),
        "hits": hits,
        "expected_full_random": round(s145.expected_hits(len(numbers)), 4),
        "expected_union_random": round(expected_union, 4),
        "excess_vs_union_random": round(hits - expected_union, 4),
    }


def prediction_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    hits = [int(row["hits"]) for row in rows]
    return {
        "n": len(rows),
        "avg_hits": round(mean(hits), 4),
        "avg_excess_vs_union_random": round(mean(float(row["excess_vs_union_random"]) for row in rows), 4),
        "ge3": sum(hit >= 3 for hit in hits),
        "ge4": sum(hit >= 4 for hit in hits),
        "ge5": sum(hit >= 5 for hit in hits),
        "exact": dict(sorted(Counter(hits).items())),
    }


def low_number_audit(cases: list[s145.PeriodCase]) -> dict[str, object]:
    rows = []
    for case in cases:
        union = sorted(s145.union_pool(case))
        low12 = tuple(union[:POOL_SIZE])
        high12 = tuple(union[-POOL_SIZE:])
        actual_low = sum(1 for number in case.actual if number <= 40)
        rows.append({
            "period": case.period,
            "union_size": len(union),
            "actual_low_1_40": actual_low,
            "low12_hits": len(set(low12) & case.actual),
            "high12_hits": len(set(high12) & case.actual),
            "low12_expected_union": round(POOL_SIZE * s145.union_hits(case) / len(union), 4),
            "low12": list(low12),
            "high12": list(high12),
        })
    return {
        "actual_low_1_40_avg": round(mean(row["actual_low_1_40"] for row in rows), 4),
        "theory_low_1_40_expected": 10.0,
        "low12_avg_hits": round(mean(row["low12_hits"] for row in rows), 4),
        "high12_avg_hits": round(mean(row["high12_hits"] for row in rows), 4),
        "low12_avg_excess_vs_union": round(mean(row["low12_hits"] - row["low12_expected_union"] for row in rows), 4),
        "low12_ge4": sum(row["low12_hits"] >= 4 for row in rows),
        "high12_ge4": sum(row["high12_hits"] >= 4 for row in rows),
        "rows": rows,
    }


def portfolio_audit(cases: list[s145.PeriodCase], predictions: list[dict[str, object]]) -> dict[str, object]:
    rows = []
    for case, prediction in zip(cases, predictions):
        pool = tuple(int(number) for number in prediction["numbers"])
        tickets = weighted_pairwise_tickets(case, pool)
        hits = [len(set(ticket) & case.actual) for ticket in tickets]
        null = random_portfolio(case, pool)
        rows.append({
            "period": case.period,
            "pool": list(pool),
            "tickets": [list(ticket) for ticket in tickets],
            "max_hits": max(hits),
            "avg_hits": round(mean(hits), 4),
            "random_avg_max_hits": round(null["avg_max_hits"], 4),
            "random_ge4_rate": round(null["ge4_rate"], 4),
            "beat_random_avg": max(hits) > null["avg_max_hits"],
        })
    return {"summary": portfolio_summary(rows), "rows": rows}


def weighted_pairwise_tickets(case: s145.PeriodCase, pool: tuple[int, ...]) -> list[tuple[int, ...]]:
    combos = [tuple(combo) for combo in itertools.combinations(pool, TICKET_SIZE)]
    selected: list[tuple[int, ...]] = []
    covered: set[tuple[int, int]] = set()
    while combos and len(selected) < TICKET_BUDGET:
        best = max(combos, key=lambda combo: ticket_key(case, combo, covered))
        selected.append(best)
        covered.update(itertools.combinations(best, 2))
        combos.remove(best)
    return selected


def ticket_key(case: s145.PeriodCase, combo: tuple[int, ...], covered: set[tuple[int, int]]) -> tuple[float, int]:
    weight = sum(number_features(case, number)["intersection"] * 1.2 + number_features(case, number)["previous"] * 0.8 for number in combo)
    novelty = sum(1 for pair in itertools.combinations(combo, 2) if pair not in covered)
    return (weight + novelty * 0.15, -sum(combo))


def random_portfolio(case: s145.PeriodCase, pool: tuple[int, ...]) -> dict[str, float]:
    rng = random.Random(f"{RANDOM_SEED}:{case.period}:{pool}")
    max_hits = []
    for _ in range(PORTFOLIO_TRIALS):
        tickets = [tuple(rng.sample(pool, TICKET_SIZE)) for _ in range(TICKET_BUDGET)]
        max_hits.append(max(len(set(ticket) & case.actual) for ticket in tickets))
    return {"avg_max_hits": mean(max_hits), "ge4_rate": mean(value >= 4 for value in max_hits)}


def portfolio_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    max_hits = [int(row["max_hits"]) for row in rows]
    return {
        "n": len(rows),
        "avg_max_hits": round(mean(max_hits), 4),
        "ge4": sum(hit >= 4 for hit in max_hits),
        "ge5": sum(hit >= 5 for hit in max_hits),
        "random_avg_max_hits": round(mean(float(row["random_avg_max_hits"]) for row in rows), 4),
        "avg_lift_vs_random": round(mean(int(row["max_hits"]) - float(row["random_avg_max_hits"]) for row in rows), 4),
        "beat_random_avg_count": sum(bool(row["beat_random_avg"]) for row in rows),
    }


def current_decision(cases: list[s145.PeriodCase], winner_name: str) -> dict[str, object]:
    selector = next(row for row in selector_grid() if row.name == winner_name)
    stage145_current = json.loads((STAGE145_DIR / "random_space_lab.json").read_text(encoding="utf-8"))["current"]
    current_case = current_case_from_stage145(stage145_current, cases[-1])
    numbers = select_numbers(current_case, selector, POOL_SIZE)
    tickets = weighted_pairwise_tickets(current_case, numbers)
    return {
        "target": stage145_current["target"],
        "selector": selector.name,
        "pool12": list(numbers),
        "tickets": [list(ticket) for ticket in tickets],
        "features": feature(current_case),
    }


def current_case_from_stage145(current: Mapping[str, object], last_case: s145.PeriodCase) -> s145.PeriodCase:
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


def build_summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage146 - Random Space Deep Dive", ""]
    lines.extend(regime_summary_lines(payload["regime_correction"]))
    lines.extend(selector_summary_lines(payload["selector_loo"]))
    lines.extend(low_audit_lines(payload["low_number_audit"]))
    lines.extend(portfolio_summary_lines(payload["portfolio_audit"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines) + "\n"


def regime_summary_lines(row: Mapping[str, object]) -> list[str]:
    observed = row["observed_best"]
    return [
        "## Regime Correction",
        "",
        f"- observed_best: `{observed['rule']}`",
        f"- support: `{observed['support']}`, avg_excess: `{observed['avg_excess']}`, ge8: `{observed['ge_count']}`",
        f"- permutation score p(max): `{row['score_p_max']}`",
        f"- permutation ge_count p(max): `{row['ge_count_p_max']}`",
        f"- null_score_quantiles: `{row['null_score_quantiles']}`",
        "",
    ]


def selector_summary_lines(row: Mapping[str, object]) -> list[str]:
    summary = row["summary"]
    return [
        "## Leave-One-Out Selector",
        "",
        f"- winner: `{row['winner']}`",
        f"- avg_hits: `{summary['avg_hits']}`",
        f"- avg_excess_vs_union_random: `{summary['avg_excess_vs_union_random']}`",
        f"- ge4/ge5: `{summary['ge4']}/{summary['ge5']}`",
        "",
    ]


def low_audit_lines(row: Mapping[str, object]) -> list[str]:
    return [
        "## Low Number Audit",
        "",
        f"- actual_low_1_40_avg: `{row['actual_low_1_40_avg']}` vs theory `10.0`",
        f"- low12_avg_hits: `{row['low12_avg_hits']}`",
        f"- high12_avg_hits: `{row['high12_avg_hits']}`",
        f"- low12_excess_vs_union_random: `{row['low12_avg_excess_vs_union']}`",
        f"- low12/high12 ge4: `{row['low12_ge4']}/{row['high12_ge4']}`",
        "",
    ]


def portfolio_summary_lines(row: Mapping[str, object]) -> list[str]:
    summary = row["summary"]
    return [
        "## Portfolio Audit",
        "",
        f"- avg_max_hits: `{summary['avg_max_hits']}`",
        f"- random_avg_max_hits: `{summary['random_avg_max_hits']}`",
        f"- avg_lift_vs_random: `{summary['avg_lift_vs_random']}`",
        f"- ge4/ge5: `{summary['ge4']}/{summary['ge5']}`",
        "",
    ]


def current_lines(row: Mapping[str, object]) -> list[str]:
    lines = [
        "## Current",
        "",
        f"- target: `{row['target']['period']}`",
        f"- selector: `{row['selector']}`",
        f"- pool12: `{format_numbers(row['pool12'])}`",
        "",
        "### Tickets",
        "",
    ]
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in row["tickets"])
    lines.append("")
    return lines


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
