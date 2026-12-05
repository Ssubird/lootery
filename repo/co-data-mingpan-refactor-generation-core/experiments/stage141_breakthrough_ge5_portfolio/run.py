"""Stage141: ge5 breakthrough via 6-code portfolio coverage.

The prior audits show weak/no in-pool ordering edge. This stage changes the
objective: if a small candidate pool already contains 5+ winning numbers, build
multiple 6-code tickets to cover as many 5-subsets of that pool as possible.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE126_DATASET = ROOT / "experiments" / "stage126_mainarch_fushi6" / "dataset.json"
STAGE140_REPORT = ROOT / "experiments" / "stage140_forward_rule_pipeline" / "forward_rule_pipeline.json"
RESULTS_PATH = DIR / "breakthrough_results.json"
SUMMARY_PATH = DIR / "summary.md"

TICKET_SIZE = 6
GE5_HITS = 5
GE4_HITS = 4
FIVE_SUBSET_SIZE = 5
BUDGETS = (1, 3, 6, 10, 20)
RANDOM_REPS = 120
RANDOM_SEED = 20260614
CURRENT_OUTPUT_NAMES = ("original_pool12", "rule_pool12", "rule_pool16")
CURRENT_BUDGETS = (3, 6, 10, 20)
AGGRESSIVE_POOL_SIZE = 9


@dataclass(frozen=True)
class PortfolioMetrics:
    ge5_events: float
    ge4_events: float
    avg_max_hits: float
    capture_of_possible: float


@dataclass(frozen=True)
class RandomEvalContext:
    pool: list[int]
    draw: set[int]
    budget: int
    period_index: int


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def as_ints(values: list[Any]) -> list[int]:
    return [int(value) for value in values]


def all_tickets(pool: list[int]) -> list[tuple[int, ...]]:
    if len(pool) < TICKET_SIZE:
        return []
    return [tuple(combo) for combo in itertools.combinations(sorted(pool), TICKET_SIZE)]


def five_subsets(ticket: tuple[int, ...]) -> set[tuple[int, ...]]:
    return set(itertools.combinations(ticket, FIVE_SUBSET_SIZE))


def score_ticket(ticket: tuple[int, ...], scores: dict[str, float]) -> float:
    return sum(float(scores.get(str(number), 0.0)) for number in ticket)


def top_score_portfolio(pool: list[int], scores: dict[str, float], budget: int) -> list[tuple[int, ...]]:
    tickets = all_tickets(pool)
    tickets.sort(key=lambda item: (score_ticket(item, scores), tuple(-n for n in item)), reverse=True)
    return tickets[:budget]


def cover_greedy_portfolio(pool: list[int], scores: dict[str, float], budget: int) -> list[tuple[int, ...]]:
    tickets = all_tickets(pool)
    selected: list[tuple[int, ...]] = []
    used: set[tuple[int, ...]] = set()
    covered: set[tuple[int, ...]] = set()
    for _ in range(min(budget, len(tickets))):
        best_ticket = max(
            (ticket for ticket in tickets if ticket not in used),
            key=lambda item: (
                len(five_subsets(item) - covered),
                score_ticket(item, scores),
                tuple(-n for n in item),
            ),
        )
        selected.append(best_ticket)
        used.add(best_ticket)
        covered.update(five_subsets(best_ticket))
    return selected


def random_portfolio(pool: list[int], budget: int, rng: random.Random) -> list[tuple[int, ...]]:
    tickets = all_tickets(pool)
    rng.shuffle(tickets)
    return tickets[:budget]


def max_hits(portfolio: list[tuple[int, ...]], draw: set[int]) -> int:
    if not portfolio:
        return 0
    return max(len(set(ticket) & draw) for ticket in portfolio)


def covered_five_count(portfolio: list[tuple[int, ...]]) -> int:
    covered: set[tuple[int, ...]] = set()
    for ticket in portfolio:
        covered.update(five_subsets(ticket))
    return len(covered)


def summarize_metrics(values: list[int], possible_count: int) -> PortfolioMetrics:
    n_periods = len(values)
    ge5 = sum(1 for value in values if value >= GE5_HITS)
    ge4 = sum(1 for value in values if value >= GE4_HITS)
    capture = ge5 / possible_count if possible_count else 0.0
    return PortfolioMetrics(
        ge5_events=float(ge5),
        ge4_events=float(ge4),
        avg_max_hits=sum(values) / n_periods if n_periods else 0.0,
        capture_of_possible=capture,
    )


def run_stage126_backtest() -> dict[str, Any]:
    records = load_json(STAGE126_DATASET)["records"]
    possible_count = sum(1 for row in records if pool_hits(row) >= GE5_HITS)
    rows: list[dict[str, Any]] = []
    for budget in BUDGETS:
        rows.append(backtest_budget(records, possible_count, budget))
    return {
        "dataset": str(STAGE126_DATASET.relative_to(ROOT)),
        "periods": len(records),
        "period_range": [records[0]["period"], records[-1]["period"]],
        "pool_ge5_possible": possible_count,
        "pool_ge5_possible_rate": possible_count / len(records),
        "budgets": rows,
        "random_reps": RANDOM_REPS,
    }


def pool_hits(row: dict[str, Any]) -> int:
    return len(set(as_ints(row["pool"])) & set(as_ints(row["draw20"])))


def backtest_budget(records: list[dict[str, Any]], possible_count: int, budget: int) -> dict[str, Any]:
    top_values: list[int] = []
    cover_values: list[int] = []
    random_sums = {"ge5": 0.0, "ge4": 0.0, "max_hits": 0.0}
    rng = random.Random(RANDOM_SEED + budget)
    for period_index, row in enumerate(records):
        pool = as_ints(row["pool"])
        draw = set(as_ints(row["draw20"]))
        scores = row.get("pool_scored") or {}
        top_values.append(max_hits(top_score_portfolio(pool, scores, budget), draw))
        cover_values.append(max_hits(cover_greedy_portfolio(pool, scores, budget), draw))
        context = RandomEvalContext(pool=pool, draw=draw, budget=budget, period_index=period_index)
        add_random_metrics(context, rng, random_sums)
    top = summarize_metrics(top_values, possible_count)
    cover = summarize_metrics(cover_values, possible_count)
    random_avg = {
        "ge5_events": random_sums["ge5"] / RANDOM_REPS,
        "ge4_events": random_sums["ge4"] / RANDOM_REPS,
        "avg_max_hits": random_sums["max_hits"] / (len(records) * RANDOM_REPS),
        "capture_of_possible": (random_sums["ge5"] / RANDOM_REPS) / possible_count
        if possible_count
        else 0.0,
    }
    return {
        "budget_6code_tickets": budget,
        "top_score": top.__dict__,
        "cover_greedy": cover.__dict__,
        "random_portfolio_mean": random_avg,
        "cover_minus_random_ge5": cover.ge5_events - random_avg["ge5_events"],
        "cover_minus_top_ge5": cover.ge5_events - top.ge5_events,
    }


def add_random_metrics(context: RandomEvalContext, rng: random.Random, sums: dict[str, float]) -> None:
    for rep in range(RANDOM_REPS):
        local_rng = random.Random(rng.randrange(10**9) + context.period_index * 1000 + rep)
        value = max_hits(random_portfolio(context.pool, context.budget, local_rng), context.draw)
        sums["ge5"] += 1.0 if value >= GE5_HITS else 0.0
        sums["ge4"] += 1.0 if value >= GE4_HITS else 0.0
        sums["max_hits"] += value


def run_current_portfolios() -> dict[str, Any]:
    if not STAGE140_REPORT.exists():
        return {"available": False, "reason": "stage140 report missing"}
    report = load_json(STAGE140_REPORT)
    outputs = {row["name"]: as_ints(row["numbers"]) for row in report.get("outputs", [])}
    current_rows = []
    for name in CURRENT_OUTPUT_NAMES:
        if name in outputs:
            current_rows.append(current_pool_rows(name, outputs[name]))
            if len(outputs[name]) > AGGRESSIVE_POOL_SIZE:
                current_rows.append(current_pool_rows(f"{name}_top9", outputs[name][:AGGRESSIVE_POOL_SIZE]))
    return {
        "available": True,
        "target": report.get("target"),
        "source_report": str(STAGE140_REPORT.relative_to(ROOT)),
        "pools": current_rows,
    }


def current_pool_rows(name: str, pool: list[int]) -> dict[str, Any]:
    budgets = []
    for budget in CURRENT_BUDGETS:
        portfolio = cover_greedy_portfolio(pool, {}, budget)
        total_fives = comb(len(pool), FIVE_SUBSET_SIZE) if len(pool) >= FIVE_SUBSET_SIZE else 0
        covered = covered_five_count(portfolio)
        budgets.append(
            {
                "budget_6code_tickets": budget,
                "covered_5subsets": covered,
                "total_5subsets": total_fives,
                "coverage_rate_if_exactly_5_pool_hits": covered / total_fives if total_fives else 0.0,
                "tickets": [format_ticket(ticket) for ticket in portfolio],
            }
        )
    return {"name": name, "pool": format_ticket(tuple(pool)), "pool_size": len(pool), "budgets": budgets}


def format_ticket(ticket: tuple[int, ...] | list[int]) -> list[str]:
    return [f"{int(number):02d}" for number in ticket]


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage141 — ge5 突破：小池 6码组合覆盖",
        "",
        "## 核心结论",
        "",
        "这次突破不再声称号码预测更准，而是把目标改成：候选池一旦包含 5 个开奖号，",
        "用多张 6 码票尽量覆盖池内 5 子集，把 ge5 事件抓出来。",
        "",
        "## Stage126 240期回测",
        "",
        "| 6码票预算 | 池内>=5上界 | top-score ge5 | cover-greedy ge5 | random均值 ge5 | cover捕获上界 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    stage = payload["stage126_backtest"]
    upper = stage["pool_ge5_possible"]
    for row in stage["budgets"]:
        lines.append(
            "| {budget} | {upper} | {top:.1f} | {cover:.1f} | {rand:.2f} | {cap:.1%} |".format(
                budget=row["budget_6code_tickets"],
                upper=upper,
                top=row["top_score"]["ge5_events"],
                cover=row["cover_greedy"]["ge5_events"],
                rand=row["random_portfolio_mean"]["ge5_events"],
                cap=row["cover_greedy"]["capture_of_possible"],
            )
        )
    lines.extend(
        [
            "",
            "## 当前目标组合",
            "",
            f"目标: {payload['current_portfolios'].get('target', {})}",
            "",
        ]
    )
    for pool in payload["current_portfolios"].get("pools", []):
        lines.append(f"### {pool['name']} ({pool['pool_size']}码池)")
        lines.append("")
        for budget in pool["budgets"]:
            lines.append(
                "- 预算 {budget} 张6码票，覆盖 {covered}/{total} 个5子集，exact5覆盖率 {rate:.2%}".format(
                    budget=budget["budget_6code_tickets"],
                    covered=budget["covered_5subsets"],
                    total=budget["total_5subsets"],
                    rate=budget["coverage_rate_if_exactly_5_pool_hits"],
                )
            )
        lines.append("")
    lines.extend(
        [
            "## 边界",
            "",
            "- 这不是正期望承诺，彩票抽水仍在。",
            "- 如果候选池当期少于 5 个开奖号，任何组合设计都不可能 ge5。",
            "- 真正突破点是：小池有池资格 edge 时，组合覆盖能显著提高把 ge5 抓出来的概率。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    payload = {
        "stage": "stage141_breakthrough_ge5_portfolio",
        "status": "research_portfolio_coverage",
        "ticket_size": TICKET_SIZE,
        "ge5_hits": GE5_HITS,
        "stage126_backtest": run_stage126_backtest(),
        "current_portfolios": run_current_portfolios(),
    }
    DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps(payload["stage126_backtest"], ensure_ascii=False, indent=2))
    print(f"\nwrote {RESULTS_PATH.relative_to(ROOT)}")
    print(f"wrote {SUMMARY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
