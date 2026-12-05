"""Stage145: random-space lab for fusion/residual Keno8 pools."""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable, Mapping

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent

HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
ARCHIVE_DIR = ROOT / "reports" / "archive"
DAILY_PATH = ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"
RESULT_PATH = DIR / "random_space_lab.json"
SUMMARY_PATH = DIR / "summary.md"

MAX_NUMBER = 80
DRAW_SIZE = 20
PICK_SIZE = 5
POOL_SIZE = 12
TICKET_SIZE = 6
PORTFOLIO_BUDGET = 6
RANDOM_SEED = 2026145
RANDOM_TRIALS = 5000
MIN_REGIME_SUPPORT = 3
REGIME_TARGET_HITS = 8


@dataclass(frozen=True)
class Draw:
    period: str
    numbers: frozenset[int]


@dataclass(frozen=True)
class PeriodCase:
    period: str
    previous_period: str
    actual: frozenset[int]
    previous: frozenset[int]
    prev_previous: frozenset[int]
    fusion_pick5: tuple[int, ...]
    fusion_pool12: tuple[int, ...]
    residual_pick5: tuple[int, ...]
    residual_pool12: tuple[int, ...]


@dataclass(frozen=True)
class ViewResult:
    period: str
    view: str
    numbers: tuple[int, ...]
    hits: int
    expected: float
    variance: float


@dataclass(frozen=True)
class Predicate:
    name: str
    test: Callable[[Mapping[str, float]], bool]


def main() -> None:
    draws = load_draws()
    cases = load_cases(draws)
    view_rows = view_results(cases)
    compression_rows = compression_results(cases)
    regime_rows = regime_scan(cases)
    current = current_payload(draws, regime_rows)
    payload = {
        "stage": "stage145_random_space_lab",
        "scope": "fusion_and_residual_only",
        "history_periods": [case.period for case in cases],
        "theory": theory_payload(view_rows),
        "regime_scan": regime_rows[:20],
        "compression": compression_payload(compression_rows),
        "current": current,
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(summary(payload), encoding="utf-8")


def load_draws() -> dict[str, Draw]:
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8-sig"))
    return {
        str(row["period"]): Draw(str(row["period"]), frozenset(int(number) for number in row["numbers"]))
        for row in rows
    }


def load_cases(draws: Mapping[str, Draw]) -> list[PeriodCase]:
    periods = sorted(draws, key=int)
    previous_by_period = {period: periods[index - 1] if index else "" for index, period in enumerate(periods)}
    cases: list[PeriodCase] = []
    for archive_period in sorted(ARCHIVE_DIR.iterdir(), key=lambda path: path.name):
        if not archive_period.is_dir() or not archive_period.name.isdigit():
            continue
        period = archive_period.name
        previous = previous_by_period.get(period)
        prev_previous = previous_by_period.get(previous or "")
        report_path = archive_period / "daily_prediction_report.json"
        if not previous or not prev_previous or period not in draws or not report_path.exists():
            continue
        extracted = extract_report(report_path)
        cases.append(
            PeriodCase(
                period=period,
                previous_period=previous,
                actual=draws[period].numbers,
                previous=draws[previous].numbers,
                prev_previous=draws[prev_previous].numbers,
                **extracted,
            )
        )
    return cases


def extract_report(path: Path) -> dict[str, tuple[int, ...]]:
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    fusion_pick5: tuple[int, ...] = ()
    fusion_pool12: tuple[int, ...] = ()
    residual_pick5: tuple[int, ...] = ()
    residual_pool12: tuple[int, ...] = ()
    for line in report.get("three_lines") or []:
        if line.get("key") == "fusion":
            fusion_pick5 = to_numbers(line.get("pick5"))
            fusion_pool12 = to_numbers(line.get("pool12"))
    for line in report.get("experiment_lines") or []:
        if line.get("source") != "residual_attention" or not isinstance(line.get("ticket"), dict):
            continue
        residual_pick5 = to_numbers(line["ticket"].get("pick5"))
        residual_pool12 = to_numbers(line["ticket"].get("pool12"))
    if not fusion_pool12 or not residual_pool12:
        raise ValueError(f"missing fusion/residual pools in {path}")
    return {
        "fusion_pick5": fusion_pick5,
        "fusion_pool12": fusion_pool12,
        "residual_pick5": residual_pick5,
        "residual_pool12": residual_pool12,
    }


def to_numbers(values: object) -> tuple[int, ...]:
    if not isinstance(values, list):
        return ()
    numbers = tuple(int(value) for value in values)
    if any(number < 1 or number > MAX_NUMBER for number in numbers):
        raise ValueError(f"invalid numbers: {values}")
    return numbers


def view_results(cases: list[PeriodCase]) -> list[ViewResult]:
    rows: list[ViewResult] = []
    for case in cases:
        for view, numbers in case_views(case).items():
            unique = tuple(dict.fromkeys(numbers))
            rows.append(
                ViewResult(
                    period=case.period,
                    view=view,
                    numbers=unique,
                    hits=len(set(unique) & case.actual),
                    expected=expected_hits(len(unique)),
                    variance=hypergeom_variance(len(unique)),
                )
            )
    return rows


def case_views(case: PeriodCase) -> dict[str, tuple[int, ...]]:
    union = tuple(dict.fromkeys(case.fusion_pool12 + case.residual_pool12))
    intersection = tuple(sorted(set(case.fusion_pool12) & set(case.residual_pool12)))
    return {
        "fusion_pick5": case.fusion_pick5,
        "residual_pick5": case.residual_pick5,
        "fusion_pool12": case.fusion_pool12,
        "residual_pool12": case.residual_pool12,
        "union_pool": union,
        "intersection": intersection,
    }


def expected_hits(size: int) -> float:
    return size * DRAW_SIZE / MAX_NUMBER


def hypergeom_variance(size: int) -> float:
    p = DRAW_SIZE / MAX_NUMBER
    finite = (MAX_NUMBER - size) / (MAX_NUMBER - 1)
    return size * p * (1 - p) * finite


def theory_payload(rows: list[ViewResult]) -> dict[str, object]:
    payload: dict[str, object] = {}
    for view in sorted({row.view for row in rows}):
        subset = [row for row in rows if row.view == view]
        payload[view] = view_summary(subset)
    return payload


def view_summary(rows: list[ViewResult]) -> dict[str, object]:
    total_hits = sum(row.hits for row in rows)
    total_expected = sum(row.expected for row in rows)
    total_variance = sum(row.variance for row in rows)
    z = (total_hits - total_expected) / math.sqrt(total_variance) if total_variance else 0.0
    ge8_probs = [tail_probability(len(row.numbers), REGIME_TARGET_HITS) for row in rows]
    ge8_obs = sum(row.hits >= REGIME_TARGET_HITS for row in rows)
    return {
        "n": len(rows),
        "avg_size": round(mean(len(row.numbers) for row in rows), 4),
        "avg_hits": round(total_hits / len(rows), 4),
        "avg_expected": round(total_expected / len(rows), 4),
        "avg_excess": round((total_hits - total_expected) / len(rows), 4),
        "z": round(z, 4),
        "exact": dict(sorted(Counter(row.hits for row in rows).items())),
        "ge5": sum(row.hits >= 5 for row in rows),
        "ge8": ge8_obs,
        "ge8_expected": round(sum(ge8_probs), 4),
        "ge8_tail_prob": round(poisson_binomial_tail(ge8_probs, ge8_obs), 6),
    }


def tail_probability(pool_size: int, threshold: int) -> float:
    upper = min(pool_size, DRAW_SIZE)
    return sum(hypergeom_probability(pool_size, hits) for hits in range(threshold, upper + 1))


def hypergeom_probability(pool_size: int, hits: int) -> float:
    return math.comb(DRAW_SIZE, hits) * math.comb(MAX_NUMBER - DRAW_SIZE, pool_size - hits) / math.comb(MAX_NUMBER, pool_size)


def poisson_binomial_tail(probs: list[float], threshold: int) -> float:
    dist = [1.0]
    for prob in probs:
        next_dist = [0.0] * (len(dist) + 1)
        for index, value in enumerate(dist):
            next_dist[index] += value * (1 - prob)
            next_dist[index + 1] += value * prob
        dist = next_dist
    return sum(dist[threshold:])


def regime_scan(cases: list[PeriodCase]) -> list[dict[str, object]]:
    predicates = regime_predicates()
    rows = []
    for depth in (1, 2):
        for combo in itertools.combinations(predicates, depth):
            rows.append(regime_result(cases, combo))
    rows = [row for row in rows if row["support"] >= MIN_REGIME_SUPPORT]
    rows.sort(key=lambda row: (-row["ge8_lift"], -row["avg_excess"], -row["support"], row["rule"]))
    return rows


def regime_predicates() -> tuple[Predicate, ...]:
    return (
        Predicate("intersection_ge4", lambda f: f["intersection_size"] >= 4),
        Predicate("intersection_ge6", lambda f: f["intersection_size"] >= 6),
        Predicate("union_size_le20", lambda f: f["union_size"] <= 20),
        Predicate("union_size_ge23", lambda f: f["union_size"] >= 23),
        Predicate("union_prev_ge7", lambda f: f["union_prev_overlap"] >= 7),
        Predicate("residual_prev_ge6", lambda f: f["residual_prev_overlap"] >= 6),
        Predicate("fusion_prev_ge4", lambda f: f["fusion_prev_overlap"] >= 4),
        Predicate("prev_repeat_ge6", lambda f: f["prev_repeat"] >= 6),
        Predicate("line_jaccard_ge30", lambda f: f["line_jaccard"] >= 0.30),
    )


def regime_features(case: PeriodCase) -> dict[str, float]:
    union = set(case.fusion_pool12) | set(case.residual_pool12)
    intersection = set(case.fusion_pool12) & set(case.residual_pool12)
    return {
        "union_size": float(len(union)),
        "intersection_size": float(len(intersection)),
        "union_prev_overlap": float(len(union & case.previous)),
        "fusion_prev_overlap": float(len(set(case.fusion_pool12) & case.previous)),
        "residual_prev_overlap": float(len(set(case.residual_pool12) & case.previous)),
        "prev_repeat": float(len(case.previous & case.prev_previous)),
        "line_jaccard": len(intersection) / len(union) if union else 0.0,
    }


def regime_result(cases: list[PeriodCase], combo: tuple[Predicate, ...]) -> dict[str, object]:
    selected = [case for case in cases if all(predicate.test(regime_features(case)) for predicate in combo)]
    if not selected:
        return {"rule": " + ".join(predicate.name for predicate in combo), "support": 0}
    all_ge8_rate = mean(union_hits(case) >= REGIME_TARGET_HITS for case in cases)
    selected_ge8_rate = mean(union_hits(case) >= REGIME_TARGET_HITS for case in selected)
    avg_excess = mean(union_hits(case) - expected_hits(len(union_pool(case))) for case in selected)
    return {
        "rule": " + ".join(predicate.name for predicate in combo),
        "support": len(selected),
        "periods": [case.period for case in selected],
        "avg_union_hits": round(mean(union_hits(case) for case in selected), 4),
        "avg_excess": round(avg_excess, 4),
        "ge8_count": sum(union_hits(case) >= REGIME_TARGET_HITS for case in selected),
        "ge8_rate": round(selected_ge8_rate, 4),
        "ge8_lift": round(selected_ge8_rate / all_ge8_rate, 4) if all_ge8_rate else 0.0,
    }


def union_pool(case: PeriodCase) -> tuple[int, ...]:
    return tuple(dict.fromkeys(case.fusion_pool12 + case.residual_pool12))


def union_hits(case: PeriodCase) -> int:
    return len(set(union_pool(case)) & case.actual)


def compression_results(cases: list[PeriodCase]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case in cases:
        selectors = selector_outputs(case)
        for name, numbers in selectors.items():
            rows.append(compression_row(case, name, numbers))
        rows.extend(portfolio_rows(case, selectors["inter_first12"], "inter_first12"))
        rows.extend(portfolio_rows(case, selectors["prev_weighted12"], "prev_weighted12"))
    return rows


def selector_outputs(case: PeriodCase) -> dict[str, tuple[int, ...]]:
    return {
        "fusion_pick5": case.fusion_pick5,
        "residual_pick5": case.residual_pick5,
        "inter_first6": inter_first(case, TICKET_SIZE),
        "prev_weighted6": prev_weighted(case, TICKET_SIZE),
        "rank_fused6": rank_fused(case, TICKET_SIZE),
        "inter_first12": inter_first(case, POOL_SIZE),
        "prev_weighted12": prev_weighted(case, POOL_SIZE),
        "rank_fused12": rank_fused(case, POOL_SIZE),
    }


def inter_first(case: PeriodCase, size: int) -> tuple[int, ...]:
    intersection = sorted(set(case.fusion_pool12) & set(case.residual_pool12), key=lambda number: source_rank(case, number))
    remainder = sorted((set(case.fusion_pool12) | set(case.residual_pool12)) - set(intersection), key=lambda number: source_rank(case, number))
    return tuple((intersection + remainder)[:size])


def prev_weighted(case: PeriodCase, size: int) -> tuple[int, ...]:
    union = set(case.fusion_pool12) | set(case.residual_pool12)
    return tuple(sorted(union, key=lambda number: prev_weight_key(case, number))[:size])


def rank_fused(case: PeriodCase, size: int) -> tuple[int, ...]:
    union = set(case.fusion_pool12) | set(case.residual_pool12)
    return tuple(sorted(union, key=lambda number: source_rank(case, number))[:size])


def source_rank(case: PeriodCase, number: int) -> tuple[float, int]:
    score = 0.0
    if number in case.fusion_pool12:
        score += POOL_SIZE + 1 - case.fusion_pool12.index(number)
    if number in case.residual_pool12:
        score += POOL_SIZE + 1 - case.residual_pool12.index(number)
    return (-score, number)


def prev_weight_key(case: PeriodCase, number: int) -> tuple[int, int, float, int]:
    intersection = number in set(case.fusion_pool12) and number in set(case.residual_pool12)
    return (
        0 if number in case.previous else 1,
        0 if intersection else 1,
        source_rank(case, number)[0],
        number,
    )


def compression_row(case: PeriodCase, name: str, numbers: tuple[int, ...]) -> dict[str, object]:
    union_size = len(union_pool(case))
    union_hit_count = union_hits(case)
    expected_conditional = len(numbers) * union_hit_count / union_size if union_size else 0.0
    return {
        "period": case.period,
        "selector": name,
        "size": len(numbers),
        "numbers": list(numbers),
        "hits": len(set(numbers) & case.actual),
        "expected_full_random": round(expected_hits(len(numbers)), 4),
        "expected_union_random": round(expected_conditional, 4),
    }


def portfolio_rows(case: PeriodCase, pool: tuple[int, ...], base_name: str) -> list[dict[str, object]]:
    tickets = greedy_pairwise_tickets(pool, PORTFOLIO_BUDGET)
    hits = [len(set(ticket) & case.actual) for ticket in tickets]
    simulated = simulate_random_portfolio(case, pool)
    return [
        {
            "period": case.period,
            "selector": f"{base_name}_portfolio{PORTFOLIO_BUDGET}",
            "size": len(pool),
            "tickets": [list(ticket) for ticket in tickets],
            "max_hits": max(hits) if hits else 0,
            "avg_ticket_hits": round(mean(hits), 4) if hits else 0.0,
            "random_portfolio_max_ge4_rate": round(simulated["max_ge4_rate"], 4),
            "random_portfolio_avg_max_hits": round(simulated["avg_max_hits"], 4),
        }
    ]


def greedy_pairwise_tickets(pool: tuple[int, ...], budget: int) -> list[tuple[int, ...]]:
    combos = [tuple(combo) for combo in itertools.combinations(pool, TICKET_SIZE)]
    covered: set[tuple[int, int]] = set()
    selected: list[tuple[int, ...]] = []
    while combos and len(selected) < budget:
        best = max(combos, key=lambda combo: (new_pair_count(combo, covered), -sum(combo)))
        selected.append(best)
        covered.update(itertools.combinations(best, 2))
        combos.remove(best)
    return selected


def new_pair_count(combo: tuple[int, ...], covered: set[tuple[int, int]]) -> int:
    return sum(1 for pair in itertools.combinations(combo, 2) if pair not in covered)


def simulate_random_portfolio(case: PeriodCase, pool: tuple[int, ...]) -> dict[str, float]:
    rng = random.Random(f"{RANDOM_SEED}:{case.period}:{pool}")
    max_hits = []
    pool_list = list(pool)
    for _ in range(RANDOM_TRIALS):
        tickets = [tuple(sorted(rng.sample(pool_list, TICKET_SIZE))) for _ in range(PORTFOLIO_BUDGET)]
        max_hits.append(max(len(set(ticket) & case.actual) for ticket in tickets))
    return {
        "avg_max_hits": mean(max_hits),
        "max_ge4_rate": mean(value >= 4 for value in max_hits),
    }


def compression_payload(rows: list[dict[str, object]]) -> dict[str, object]:
    payload: dict[str, object] = {}
    for selector in sorted({str(row["selector"]) for row in rows}):
        subset = [row for row in rows if row["selector"] == selector]
        payload[selector] = selector_summary(subset)
    return payload


def selector_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    if "hits" in rows[0]:
        hits = [int(row["hits"]) for row in rows]
        return {
            "n": len(rows),
            "avg_hits": round(mean(hits), 4),
            "avg_excess_vs_full_random": round(mean(row["hits"] - row["expected_full_random"] for row in rows), 4),
            "avg_excess_vs_union_random": round(mean(row["hits"] - row["expected_union_random"] for row in rows), 4),
            "ge3": sum(value >= 3 for value in hits),
            "ge4": sum(value >= 4 for value in hits),
            "ge5": sum(value >= 5 for value in hits),
        }
    max_hits = [int(row["max_hits"]) for row in rows]
    return {
        "n": len(rows),
        "avg_max_hits": round(mean(max_hits), 4),
        "ge4": sum(value >= 4 for value in max_hits),
        "ge5": sum(value >= 5 for value in max_hits),
        "random_avg_max_hits": round(mean(row["random_portfolio_avg_max_hits"] for row in rows), 4),
        "random_ge4_rate": round(mean(row["random_portfolio_max_ge4_rate"] for row in rows), 4),
    }


def current_payload(draws: Mapping[str, Draw], regime_rows: list[dict[str, object]]) -> dict[str, object]:
    report = json.loads(DAILY_PATH.read_text(encoding="utf-8-sig"))
    target = report["target"]
    fusion_pick5, fusion_pool12, residual_pick5, residual_pool12 = current_lines(report)
    latest_period = max(draws, key=int)
    previous_periods = sorted(draws, key=int)
    prev_previous_period = previous_periods[-2]
    case = PeriodCase(
        period=str(target["period"]),
        previous_period=latest_period,
        actual=frozenset(),
        previous=draws[latest_period].numbers,
        prev_previous=draws[prev_previous_period].numbers,
        fusion_pick5=fusion_pick5,
        fusion_pool12=fusion_pool12,
        residual_pick5=residual_pick5,
        residual_pool12=residual_pool12,
    )
    selectors = selector_outputs(case)
    fired = fired_regimes(case, regime_rows[:20])
    return {
        "target": target,
        "latest_settled": latest_period,
        "features": regime_features(case),
        "fired_top_regimes": fired,
        "fusion_pool12": list(fusion_pool12),
        "residual_pool12": list(residual_pool12),
        "union_pool": list(union_pool(case)),
        "intersection": sorted(set(fusion_pool12) & set(residual_pool12)),
        "selectors": {name: list(numbers) for name, numbers in selectors.items()},
        "tickets": {
            "inter_first12_portfolio6": [list(ticket) for ticket in greedy_pairwise_tickets(selectors["inter_first12"], PORTFOLIO_BUDGET)],
            "prev_weighted12_portfolio6": [list(ticket) for ticket in greedy_pairwise_tickets(selectors["prev_weighted12"], PORTFOLIO_BUDGET)],
        },
    }


def current_lines(report: Mapping[str, object]) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    fusion_pick5: tuple[int, ...] = ()
    fusion_pool12: tuple[int, ...] = ()
    residual_pick5: tuple[int, ...] = ()
    residual_pool12: tuple[int, ...] = ()
    for line in report.get("three_lines") or []:
        if isinstance(line, Mapping) and line.get("key") == "fusion":
            fusion_pick5 = to_numbers(line.get("pick5"))
            fusion_pool12 = to_numbers(line.get("pool12"))
    for line in report.get("experiment_lines") or []:
        if isinstance(line, Mapping) and line.get("source") == "residual_attention" and isinstance(line.get("ticket"), Mapping):
            residual_pick5 = to_numbers(line["ticket"].get("pick5"))
            residual_pool12 = to_numbers(line["ticket"].get("pool12"))
    return fusion_pick5, fusion_pool12, residual_pick5, residual_pool12


def fired_regimes(case: PeriodCase, regimes: list[dict[str, object]]) -> list[dict[str, object]]:
    predicate_by_name = {predicate.name: predicate for predicate in regime_predicates()}
    features = regime_features(case)
    fired = []
    for regime in regimes:
        names = str(regime["rule"]).split(" + ")
        if all(predicate_by_name[name].test(features) for name in names):
            fired.append(regime)
    return fired


def summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage145 - Random Space Lab", "", "Scope: fusion + residual only.", ""]
    lines.extend(theory_lines(payload["theory"]))
    lines.extend(regime_lines(payload["regime_scan"]))
    lines.extend(compression_lines(payload["compression"]))
    lines.extend(current_lines_md(payload["current"]))
    return "\n".join(lines) + "\n"


def theory_lines(theory: Mapping[str, object]) -> list[str]:
    lines = ["## Theory Baseline", "", "| view | size | avg hit | expected | excess | z | ge8 obs/exp |", "|---|---:|---:|---:|---:|---:|---:|"]
    for view, row in theory.items():
        lines.append(
            f"| {view} | {row['avg_size']:.2f} | {row['avg_hits']:.3f} | {row['avg_expected']:.3f} | "
            f"{row['avg_excess']:.3f} | {row['z']:.2f} | {row['ge8']}/{row['ge8_expected']:.2f} |"
        )
    lines.append("")
    return lines


def regime_lines(regimes: list[dict[str, object]]) -> list[str]:
    lines = ["## Top Regimes", "", "| rule | support | avg union hit | excess | ge8 | lift |", "|---|---:|---:|---:|---:|---:|"]
    for row in regimes[:10]:
        lines.append(
            f"| {row['rule']} | {row['support']} | {row['avg_union_hits']:.2f} | {row['avg_excess']:.2f} | "
            f"{row['ge8_count']} | {row['ge8_lift']:.2f} |"
        )
    lines.append("")
    return lines


def compression_lines(compression: Mapping[str, object]) -> list[str]:
    lines = ["## Compression", "", "| selector | metric | avg | ge4 | ge5 |", "|---|---|---:|---:|---:|"]
    for selector, row in compression.items():
        if "avg_hits" in row:
            lines.append(f"| {selector} | hit | {row['avg_hits']:.3f} | {row['ge4']} | {row['ge5']} |")
        else:
            lines.append(f"| {selector} | max ticket | {row['avg_max_hits']:.3f} | {row['ge4']} | {row['ge5']} |")
    lines.append("")
    return lines


def current_lines_md(current: Mapping[str, object]) -> list[str]:
    selectors = current["selectors"]
    lines = [
        "## Current Target",
        "",
        f"- target: `{current['target']['period']}`",
        f"- latest_settled: `{current['latest_settled']}`",
        f"- intersection: `{format_numbers(current['intersection'])}`",
        f"- inter_first12: `{format_numbers(selectors['inter_first12'])}`",
        f"- prev_weighted12: `{format_numbers(selectors['prev_weighted12'])}`",
        "",
        "### inter_first12 portfolio6",
        "",
    ]
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in current["tickets"]["inter_first12_portfolio6"])
    lines.extend(["", "### prev_weighted12 portfolio6", ""])
    lines.extend(f"- `{format_numbers(ticket)}`" for ticket in current["tickets"]["prev_weighted12_portfolio6"])
    lines.append("")
    return lines


def format_numbers(numbers: list[int] | tuple[int, ...]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
