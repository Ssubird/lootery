"""Stage154: distill forward rules from the recent hot low-intersection pool."""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable, Mapping, Sequence

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
STAGE145_DIR = ROOT / "experiments" / "stage145_random_space_lab"
STAGE147_DIR = ROOT / "experiments" / "stage147_temporal_rule_stress"
sys.path.insert(0, str(STAGE145_DIR))
sys.path.insert(0, str(STAGE147_DIR))

from rule_selectors import union_numbers  # noqa: E402

sys.path.remove(str(STAGE147_DIR))
import run as s145  # noqa: E402

DIR = Path(__file__).resolve().parent
RESULT_PATH = DIR / "hot_pool_rule_distillation.json"
SUMMARY_PATH = DIR / "summary.md"

POOL_SIZE = 12
MIN_SUPPORT = 3
MAX_RULE_DEPTH = 3
MIN_TRAIN_PERIODS = 8
LOW_CUTOFF = 40
GE3 = 3
GE4 = 4
GE5 = 5
GE4_WEIGHT = 0.30
GE5_WEIGHT = 0.55
SUPPORT_WEIGHT = 0.03
FALLBACK_SELECTOR = "low12"


@dataclass(frozen=True)
class Predicate:
    name: str
    test: Callable[[Mapping[str, float]], bool]


@dataclass(frozen=True)
class RuleCard:
    rule: str
    predicates: tuple[Predicate, ...]
    selector: str
    support: int
    avg_hits: float
    ge4: int
    ge5: int
    score: float


def main() -> None:
    cases = s145.load_cases(s145.load_draws())
    current = current_case(cases[-1])
    selector_rows = selector_audit(cases)
    rules = scan_rule_cards(cases)
    walk = walk_forward_rules(cases)
    fired = fired_rules(current, rules)
    payload = {
        "stage": "stage154_hot_pool_rule_distillation",
        "scope": "distill_rules_not_fixed_numbers",
        "periods": [case.period for case in cases],
        "selector_audit": selector_rows,
        "top_rule_cards": [rule_to_dict(rule) for rule in rules[:12]],
        "walk_forward": walk,
        "current": current_payload(current, fired),
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(build_summary(payload), encoding="utf-8")


def selector_audit(cases: list[s145.PeriodCase]) -> dict[str, object]:
    selectors = {
        "low_intersection12": low_intersection_pool,
        "low12": low_pool,
        "intersection_rank12": intersection_rank_pool,
        "anti_previous12": anti_previous_pool,
    }
    return {
        name: summarize_pool_rows([pool_row(case, name, choose(case)) for case in cases])
        for name, choose in selectors.items()
    }


def scan_rule_cards(cases: list[s145.PeriodCase]) -> list[RuleCard]:
    cards = []
    preds = predicates()
    for selector in ("low_intersection12", "low12", "intersection_rank12", "anti_previous12"):
        for depth in range(1, MAX_RULE_DEPTH + 1):
            for combo in itertools.combinations(preds, depth):
                card = fit_rule_card(cases, selector, combo)
                if card.support >= MIN_SUPPORT:
                    cards.append(card)
    cards.sort(key=lambda card: (-card.score, -card.avg_hits, -card.ge5, -card.ge4, card.rule))
    return cards


def fit_rule_card(
    cases: list[s145.PeriodCase],
    selector: str,
    combo: tuple[Predicate, ...],
) -> RuleCard:
    selected = [case for case in cases if all(predicate.test(case_features(case)) for predicate in combo)]
    rule_name = " + ".join(predicate.name for predicate in combo)
    if not selected:
        return RuleCard(rule_name, combo, selector, 0, 0.0, 0, 0, -999.0)
    rows = [pool_row(case, selector, selector_pool(selector, case)) for case in selected]
    hits = [int(row["hits"]) for row in rows]
    score = mean(hits) + sum(hit >= GE4 for hit in hits) * GE4_WEIGHT + sum(hit >= GE5 for hit in hits) * GE5_WEIGHT
    score += len(selected) * SUPPORT_WEIGHT
    return RuleCard(
        rule=rule_name,
        predicates=combo,
        selector=selector,
        support=len(selected),
        avg_hits=round(mean(hits), 4),
        ge4=sum(hit >= GE4 for hit in hits),
        ge5=sum(hit >= GE5 for hit in hits),
        score=round(score, 6),
    )


def predicates() -> tuple[Predicate, ...]:
    return (
        Predicate("union_le18", lambda row: row["union_size"] <= 18),
        Predicate("union_le20", lambda row: row["union_size"] <= 20),
        Predicate("intersection_ge6", lambda row: row["intersection_size"] >= 6),
        Predicate("intersection_ge5", lambda row: row["intersection_size"] >= 5),
        Predicate("jaccard_ge40", lambda row: row["line_jaccard"] >= 0.40),
        Predicate("union_prev_ge7", lambda row: row["union_prev_overlap"] >= 7),
        Predicate("residual_prev_ge6", lambda row: row["residual_prev_overlap"] >= 6),
        Predicate("fusion_prev_ge5", lambda row: row["fusion_prev_overlap"] >= 5),
        Predicate("prev_repeat_ge6", lambda row: row["prev_repeat"] >= 6),
        Predicate("prev_low_ge11", lambda row: row["prev_low_count"] >= 11),
        Predicate("low_in_union_le9", lambda row: row["low_in_union"] <= 9),
        Predicate("low_in_union_ge11", lambda row: row["low_in_union"] >= 11),
    )


def walk_forward_rules(cases: list[s145.PeriodCase]) -> dict[str, object]:
    rows = []
    choices = []
    for index in range(MIN_TRAIN_PERIODS, len(cases)):
        train = cases[:index]
        test = cases[index]
        fitted = scan_rule_cards(train)
        chosen = choose_rule_for_case(test, fitted)
        choices.append(chosen["selector"])
        pool = selector_pool(str(chosen["selector"]), test)
        row = pool_row(test, str(chosen["selector"]), pool)
        row["rule"] = chosen["rule"]
        rows.append(row)
    return {
        "summary": summarize_pool_rows(rows),
        "choice_frequency": dict(Counter(choices)),
        "rows": rows,
    }


def choose_rule_for_case(case: s145.PeriodCase, rules: list[RuleCard]) -> dict[str, object]:
    for rule in rules:
        if all(predicate.test(case_features(case)) for predicate in rule.predicates):
            return {"rule": rule.rule, "selector": rule.selector, "score": rule.score}
    return {"rule": "fallback_low12", "selector": FALLBACK_SELECTOR, "score": 0.0}


def fired_rules(case: s145.PeriodCase, rules: list[RuleCard]) -> list[RuleCard]:
    return [rule for rule in rules if all(predicate.test(case_features(case)) for predicate in rule.predicates)]


def selector_pool(selector: str, case: s145.PeriodCase) -> tuple[int, ...]:
    if selector == "low_intersection12":
        return low_intersection_pool(case)
    if selector == "low12":
        return low_pool(case)
    if selector == "intersection_rank12":
        return intersection_rank_pool(case)
    if selector == "anti_previous12":
        return anti_previous_pool(case)
    raise ValueError(f"unknown selector: {selector}")


def low_intersection_pool(case: s145.PeriodCase) -> tuple[int, ...]:
    both = set(case.fusion_pool12) & set(case.residual_pool12)
    return tuple(sorted(union_numbers(case), key=lambda number: (number not in both, number))[:POOL_SIZE])


def low_pool(case: s145.PeriodCase) -> tuple[int, ...]:
    return tuple(sorted(union_numbers(case))[:POOL_SIZE])


def intersection_rank_pool(case: s145.PeriodCase) -> tuple[int, ...]:
    both = set(case.fusion_pool12) & set(case.residual_pool12)
    return tuple(sorted(union_numbers(case), key=lambda number: (number not in both, -source_rank(case, number), number))[:POOL_SIZE])


def anti_previous_pool(case: s145.PeriodCase) -> tuple[int, ...]:
    return tuple(sorted(union_numbers(case), key=lambda number: (number in case.previous, -source_rank(case, number), number))[:POOL_SIZE])


def source_rank(case: s145.PeriodCase, number: int) -> int:
    score = 0
    if number in case.fusion_pool12:
        score += POOL_SIZE + 1 - case.fusion_pool12.index(number)
    if number in case.residual_pool12:
        score += POOL_SIZE + 1 - case.residual_pool12.index(number)
    return score


def pool_row(case: s145.PeriodCase, name: str, pool: tuple[int, ...]) -> dict[str, object]:
    hits = len(set(pool) & case.actual)
    union_hits = len(set(union_numbers(case)) & case.actual)
    expected = POOL_SIZE * union_hits / len(union_numbers(case))
    return {
        "period": case.period,
        "selector": name,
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


def case_features(case: s145.PeriodCase) -> dict[str, float]:
    base = s145.regime_features(case)
    union = set(union_numbers(case))
    base["low_in_union"] = float(sum(number <= LOW_CUTOFF for number in union))
    base["prev_low_count"] = float(sum(number <= LOW_CUTOFF for number in case.previous))
    return base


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


def current_payload(case: s145.PeriodCase, fired: list[RuleCard]) -> dict[str, object]:
    chosen = fired[0] if fired else RuleCard("fallback_low12", (), FALLBACK_SELECTOR, 0, 0.0, 0, 0, 0.0)
    return {
        "target": case.period,
        "latest_settled": case.previous_period,
        "features": case_features(case),
        "chosen_rule": rule_to_dict(chosen),
        "fired_rules": [rule_to_dict(rule) for rule in fired[:8]],
        "pool12": list(selector_pool(chosen.selector, case)),
    }


def rule_to_dict(rule: RuleCard) -> dict[str, object]:
    return {
        "rule": rule.rule,
        "selector": rule.selector,
        "support": rule.support,
        "avg_hits": rule.avg_hits,
        "ge4": rule.ge4,
        "ge5": rule.ge5,
        "score": rule.score,
    }


def build_summary(payload: Mapping[str, object]) -> str:
    lines = ["# Stage154 - Hot Pool Rule Distillation", ""]
    lines.extend(selector_lines(payload["selector_audit"]))
    lines.extend(rule_lines(payload["top_rule_cards"]))
    lines.extend(walk_lines(payload["walk_forward"]))
    lines.extend(current_lines(payload["current"]))
    return "\n".join(lines) + "\n"


def selector_lines(audit: Mapping[str, object]) -> list[str]:
    lines = ["## Selector Audit", "", "| selector | avg | excess | ge4 | ge5 | exact |", "|---|---:|---:|---:|---:|---|"]
    for name, row in audit.items():
        lines.append(f"| {name} | {row['avg_hits']:.3f} | {row['avg_excess_vs_union_random']:.3f} | {row['ge4']} | {row['ge5']} | `{row['exact']}` |")
    lines.append("")
    return lines


def rule_lines(rules: Sequence[Mapping[str, object]]) -> list[str]:
    lines = ["## Distilled Rule Cards", "", "| rule | selector | support | avg | ge4 | ge5 | score |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in rules[:10]:
        lines.append(f"| {row['rule']} | {row['selector']} | {row['support']} | {row['avg_hits']:.3f} | {row['ge4']} | {row['ge5']} | {row['score']:.3f} |")
    lines.append("")
    return lines


def walk_lines(walk: Mapping[str, object]) -> list[str]:
    summary = walk["summary"]
    return [
        "## Walk-forward Rule Selector",
        "",
        f"- avg_hits: `{summary['avg_hits']}`",
        f"- excess: `{summary['avg_excess_vs_union_random']}`",
        f"- ge4/ge5: `{summary['ge4']}/{summary['ge5']}`",
        f"- choice_frequency: `{walk['choice_frequency']}`",
        "",
    ]


def current_lines(current: Mapping[str, object]) -> list[str]:
    chosen = current["chosen_rule"]
    return [
        "## Current Rule",
        "",
        f"- target: `{current['target']}`",
        f"- chosen_rule: `{chosen['rule']}`",
        f"- selector: `{chosen['selector']}`",
        f"- support/avg/ge4/ge5: `{chosen['support']}/{chosen['avg_hits']}/{chosen['ge4']}/{chosen['ge5']}`",
        f"- features: `{current['features']}`",
        f"- pool12: `{format_numbers(current['pool12'])}`",
        "",
    ]


def format_numbers(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


if __name__ == "__main__":
    main()
