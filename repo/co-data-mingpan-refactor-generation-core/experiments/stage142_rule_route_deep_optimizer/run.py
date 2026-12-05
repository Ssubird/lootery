"""Stage142: deeper rule-route optimization for ge5 portfolios.

This stage keeps the rule route alive, but moves the optimization target from
"rank one 6-code ticket" to "choose a rule pool size and cover it with 6-code
tickets." It reports full-sample and discovery/validation behavior so the route
does not silently become another overfit story.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE126_DATASET = ROOT / "experiments" / "stage126_mainarch_fushi6" / "dataset.json"
STAGE140_REPORT = ROOT / "experiments" / "stage140_forward_rule_pipeline" / "forward_rule_pipeline.json"
RESULTS_PATH = DIR / "rule_route_optimizer.json"
SUMMARY_PATH = DIR / "summary.md"

TICKET_SIZE = 6
FIVE_SIZE = 5
GE5 = 5
GE4 = 4
POOL_SIZES = tuple(range(6, 13))
BUDGETS = (3, 6, 10, 20)
TOP_ROWS = 10
CURRENT_SOURCE_POOL = "rule_pool12"


@dataclass(frozen=True)
class Route:
    order: str
    pool_size: int
    portfolio: str


@dataclass(frozen=True)
class EvalRow:
    route: Route
    periods: int
    possible_ge5: int
    ge5_events: int
    ge4_events: int
    avg_max_hits: float


@dataclass(frozen=True)
class PortfolioContext:
    pool: list[int]
    scores: dict[str, float]
    route: Route
    budget: int


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def as_ints(values: list[Any]) -> list[int]:
    return [int(value) for value in values]


def order_pool(row: dict[str, Any], order: str) -> list[int]:
    numbers = as_ints(row["pool"])
    scores = row.get("pool_scored") or {}
    ranked = sorted(numbers, key=lambda n: (-float(scores.get(str(n), 0.0)), n))
    if order == "top":
        return ranked
    if order == "spread":
        return spread_ranked(ranked)
    raise ValueError(f"unknown order: {order}")


def spread_ranked(ranked: list[int]) -> list[int]:
    selected: list[int] = []
    for number in ranked:
        if not selected or min(abs(number - item) for item in selected) >= 8:
            selected.append(number)
    for number in ranked:
        if number not in selected:
            selected.append(number)
    return selected


def ticket_score(ticket: tuple[int, ...], scores: dict[str, float]) -> float:
    return sum(float(scores.get(str(number), 0.0)) for number in ticket)


def all_tickets(pool: list[int]) -> list[tuple[int, ...]]:
    if len(pool) < TICKET_SIZE:
        return []
    return [tuple(combo) for combo in itertools.combinations(sorted(pool), TICKET_SIZE)]


def five_subsets(ticket: tuple[int, ...]) -> set[tuple[int, ...]]:
    return set(itertools.combinations(ticket, FIVE_SIZE))


def build_portfolio(context: PortfolioContext) -> list[tuple[int, ...]]:
    if context.route.portfolio == "score":
        return score_portfolio(context.pool, context.scores, context.budget)
    if context.route.portfolio == "cover":
        return cover_portfolio(context.pool, context.scores, context.budget)
    raise ValueError(f"unknown portfolio mode: {context.route.portfolio}")


def score_portfolio(pool: list[int], scores: dict[str, float], budget: int) -> list[tuple[int, ...]]:
    tickets = all_tickets(pool)
    tickets.sort(key=lambda item: (ticket_score(item, scores), tuple(-n for n in item)), reverse=True)
    return tickets[:budget]


def cover_portfolio(pool: list[int], scores: dict[str, float], budget: int) -> list[tuple[int, ...]]:
    tickets = all_tickets(pool)
    used: set[tuple[int, ...]] = set()
    covered: set[tuple[int, ...]] = set()
    selected: list[tuple[int, ...]] = []
    for _ in range(min(budget, len(tickets))):
        best = max(
            (ticket for ticket in tickets if ticket not in used),
            key=lambda item: (
                len(five_subsets(item) - covered),
                ticket_score(item, scores),
                tuple(-n for n in item),
            ),
        )
        selected.append(best)
        used.add(best)
        covered.update(five_subsets(best))
    return selected


def max_hits(portfolio: list[tuple[int, ...]], draw: set[int]) -> int:
    if not portfolio:
        return 0
    return max(len(set(ticket) & draw) for ticket in portfolio)


def routes() -> list[Route]:
    return [
        Route(order=order, pool_size=size, portfolio=portfolio)
        for order in ("top", "spread")
        for size in POOL_SIZES
        for portfolio in ("score", "cover")
    ]


def evaluate(records: list[dict[str, Any]], route: Route, budget: int) -> EvalRow:
    ge5_events = 0
    ge4_events = 0
    max_total = 0
    possible = 0
    for row in records:
        pool = order_pool(row, route.order)[: route.pool_size]
        draw = set(as_ints(row["draw20"]))
        possible += 1 if len(set(pool) & draw) >= GE5 else 0
        context = PortfolioContext(pool=pool, scores=row.get("pool_scored") or {}, route=route, budget=budget)
        portfolio = build_portfolio(context)
        value = max_hits(portfolio, draw)
        ge5_events += 1 if value >= GE5 else 0
        ge4_events += 1 if value >= GE4 else 0
        max_total += value
    return EvalRow(
        route=route,
        periods=len(records),
        possible_ge5=possible,
        ge5_events=ge5_events,
        ge4_events=ge4_events,
        avg_max_hits=max_total / len(records) if records else 0.0,
    )


def row_payload(row: EvalRow) -> dict[str, Any]:
    capture = row.ge5_events / row.possible_ge5 if row.possible_ge5 else 0.0
    return {
        "order": row.route.order,
        "pool_size": row.route.pool_size,
        "portfolio": row.route.portfolio,
        "periods": row.periods,
        "possible_ge5": row.possible_ge5,
        "ge5_events": row.ge5_events,
        "ge4_events": row.ge4_events,
        "avg_max_hits": row.avg_max_hits,
        "capture_of_route_possible": capture,
    }


def scan_budget(records: list[dict[str, Any]], budget: int) -> list[EvalRow]:
    rows = [evaluate(records, route, budget) for route in routes()]
    rows.sort(key=lambda item: (item.ge5_events, item.ge4_events, item.avg_max_hits), reverse=True)
    return rows


def split_audit(records: list[dict[str, Any]], budget: int) -> dict[str, Any]:
    midpoint = len(records) // 2
    discovery = scan_budget(records[:midpoint], budget)
    selected = discovery[0].route
    validation = evaluate(records[midpoint:], selected, budget)
    validation_best = scan_budget(records[midpoint:], budget)[0]
    return {
        "budget": budget,
        "selected_on_discovery": row_payload(discovery[0]),
        "selected_route_on_validation": row_payload(validation),
        "best_route_on_validation": row_payload(validation_best),
    }


def run_backtest() -> dict[str, Any]:
    records = load_json(STAGE126_DATASET)["records"]
    budget_rows = []
    split_rows = []
    for budget in BUDGETS:
        scan = scan_budget(records, budget)
        budget_rows.append({"budget": budget, "top_routes": [row_payload(row) for row in scan[:TOP_ROWS]]})
        split_rows.append(split_audit(records, budget))
    return {
        "dataset": str(STAGE126_DATASET.relative_to(ROOT)),
        "periods": len(records),
        "period_range": [records[0]["period"], records[-1]["period"]],
        "route_count": len(routes()),
        "budgets": budget_rows,
        "split_audit": split_rows,
    }


def load_current_pool(name: str) -> list[int]:
    report = load_json(STAGE140_REPORT)
    outputs = {row["name"]: as_ints(row["numbers"]) for row in report.get("outputs", [])}
    if name not in outputs:
        raise KeyError(f"missing current output pool: {name}")
    return outputs[name]


def current_portfolios(backtest: dict[str, Any]) -> dict[str, Any]:
    report = load_json(STAGE140_REPORT)
    pool = load_current_pool(CURRENT_SOURCE_POOL)
    selected = []
    for budget_row in backtest["budgets"]:
        route = route_from_payload(budget_row["top_routes"][0])
        sliced = apply_current_order(pool, route.order)[: route.pool_size]
        context = PortfolioContext(pool=sliced, scores={}, route=route, budget=int(budget_row["budget"]))
        portfolio = build_portfolio(context)
        selected.append(
            {
                "budget": budget_row["budget"],
                "route": route_payload(route),
                "pool": format_numbers(sliced),
                "tickets": [format_numbers(ticket) for ticket in portfolio],
            }
        )
    return {
        "target": report.get("target"),
        "source_pool": CURRENT_SOURCE_POOL,
        "selected": selected,
    }


def route_from_payload(payload: dict[str, Any]) -> Route:
    return Route(
        order=str(payload["order"]),
        pool_size=int(payload["pool_size"]),
        portfolio=str(payload["portfolio"]),
    )


def apply_current_order(pool: list[int], order: str) -> list[int]:
    if order == "top":
        return list(pool)
    if order == "spread":
        return spread_ranked(list(pool))
    raise ValueError(f"unknown order: {order}")


def route_payload(route: Route) -> dict[str, Any]:
    return {"order": route.order, "pool_size": route.pool_size, "portfolio": route.portfolio}


def format_numbers(values: tuple[int, ...] | list[int]) -> list[str]:
    return [f"{int(value):02d}" for value in values]


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage142 — 规则路线深度优化",
        "",
        "## 结论",
        "",
        "规则路线继续做，但优化目标必须是：规则池大小 + 6码组合覆盖。",
        "前半发现/后半验证显示，极端压池会漂，稳定路线偏向 10-12 码保池资格再覆盖。",
        "",
        "## 全样本最佳路线",
        "",
        "| 预算 | 最佳路线 | ge5 | ge4 | 池内>=5 | 捕获率 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for budget_row in payload["backtest"]["budgets"]:
        best = budget_row["top_routes"][0]
        lines.append(
            "| {budget} | {route} | {ge5} | {ge4} | {possible} | {capture:.1%} |".format(
                budget=budget_row["budget"],
                route=route_label(best),
                ge5=best["ge5_events"],
                ge4=best["ge4_events"],
                possible=best["possible_ge5"],
                capture=best["capture_of_route_possible"],
            )
        )
    lines.extend(["", "## 切分审计", "", "| 预算 | 前半选中 | 后半表现 | 后半最优 |", "|---:|---|---|---|"])
    for row in payload["backtest"]["split_audit"]:
        lines.append(
            "| {budget} | {disc} | {val} | {best} |".format(
                budget=row["budget"],
                disc=short_metric(row["selected_on_discovery"]),
                val=short_metric(row["selected_route_on_validation"]),
                best=short_metric(row["best_route_on_validation"]),
            )
        )
    lines.extend(["", "## 当前目标 rule_pool12 路线票", ""])
    for item in payload["current"]["selected"]:
        lines.append(f"### 预算 {item['budget']} 路线 {route_label(item['route'])}")
        lines.append("")
        lines.append("池: " + " ".join(item["pool"]))
        lines.append("")
        for ticket in item["tickets"]:
            lines.append("- " + " ".join(ticket))
        lines.append("")
    lines.extend(
        [
            "## 边界",
            "",
            "- 这不是正收益保证；它只优化 ge5 抓取结构。",
            "- 如果规则池当期不足 5 个开奖号，任何 6码组合都无解。",
            "- 后半验证显示路线会漂，不能只按前半 ge5 最大值硬选。",
        ]
    )
    return "\n".join(lines) + "\n"


def route_label(row: dict[str, Any]) -> str:
    return f"{row['order']}{row['pool_size']}:{row['portfolio']}"


def short_metric(row: dict[str, Any]) -> str:
    return f"{route_label(row)} ge5={row['ge5_events']}, ge4={row['ge4_events']}"


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    backtest = run_backtest()
    payload = {
        "stage": "stage142_rule_route_deep_optimizer",
        "status": "research_route_optimizer",
        "backtest": backtest,
        "current": current_portfolios(backtest),
    }
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps(payload["backtest"], ensure_ascii=False, indent=2)[:5000])
    print(f"\nwrote {RESULTS_PATH.relative_to(ROOT)}")
    print(f"wrote {SUMMARY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
