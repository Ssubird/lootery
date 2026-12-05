"""Stage143: human-style choice simulation from latent overfit rule cards.

The latent parameters are not used as forward predictors. They are translated
into switch-like rule cards. A simulated human looks at the previous draw shape,
chooses a card order, and collects numbers without numeric scoring.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT_PARENT_LEVELS = 2
ROOT = Path(__file__).resolve().parents[ROOT_PARENT_LEVELS]
DIR = Path(__file__).resolve().parent
STAGE126_DATASET = ROOT / "experiments" / "stage126_mainarch_fushi6" / "dataset.json"
STAGE140_REPORT = ROOT / "experiments" / "stage140_forward_rule_pipeline" / "forward_rule_pipeline.json"
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
RESULTS_PATH = DIR / "latent_human_choice.json"
SUMMARY_PATH = DIR / "summary.md"

MAX_NUMBER = 80
MIRROR_SUM = 81
TICKET_SIZE = 6
FIVE_SIZE = 5
GE5 = 5
GE4 = 4
POOL_SIZES = (8, 9, 10, 11, 12)
BUDGETS = (1, 3, 6, 10, 20)
TOP_ROWS = 12
RUN_HEAVY_THRESHOLD = 4
TAIL_CLUSTER_THRESHOLD = 4
LOW_HEAVY_THRESHOLD = 11
SOURCE_POOL_NAME = "rule_pool12"

SOURCE_OFFSETS = (
    ("anchor_neighbor2", (-2, 2)),
    ("anchor_tail10", (-10, 10)),
    ("anchor_tail20", (-20, 20)),
    ("anchor_neighbor1", (-1, 1)),
)

PERSONAS: dict[str, tuple[str, ...]] = {
    "stable": ("original", "low_foundation", "anchor_tail20", "anchor_neighbor2", "mirror"),
    "volatile": ("prev_neighbor2", "prev_tail10", "anchor_neighbor2", "original", "prev_neighbor1"),
    "tail_watch": ("anchor_tail20", "prev_tail10", "low_foundation", "original", "mirror"),
    "run_avoid": ("bridge", "endpoint", "anchor_tail20", "original", "prev_neighbor2"),
}


@dataclass(frozen=True)
class HistoryRow:
    period: str
    numbers: tuple[int, ...]


@dataclass(frozen=True)
class ChoiceContext:
    anchors: tuple[int, ...]
    previous: tuple[int, ...]


@dataclass(frozen=True)
class ChoiceRoute:
    persona: str
    pool_size: int
    budget: int


@dataclass(frozen=True)
class EvalRow:
    route: ChoiceRoute
    periods: int
    ge5_events: int
    ge4_events: int
    avg_max_hits: float
    possible_ge5: int


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def as_ints(values: list[Any]) -> tuple[int, ...]:
    return tuple(int(value) for value in values)


def load_history() -> list[HistoryRow]:
    rows = [HistoryRow(str(row["period"]), as_ints(row["numbers"])) for row in load_json(HISTORY_PATH)]
    if len(rows) > 1 and rows[0].period > rows[-1].period:
        rows = list(reversed(rows))
    return rows


def previous_by_period(history: list[HistoryRow]) -> dict[str, tuple[int, ...]]:
    return {history[index].period: history[index - 1].numbers for index in range(1, len(history))}


def in_range(number: int) -> bool:
    return 1 <= number <= MAX_NUMBER


def append_unique(values: list[int], number: int) -> None:
    if in_range(number) and number not in values:
        values.append(number)


def derived_from_anchors(anchors: tuple[int, ...]) -> dict[str, list[int]]:
    cards: dict[str, list[int]] = {"mirror": [], "bridge": []}
    for name, offsets in SOURCE_OFFSETS:
        cards[name] = []
        for anchor in anchors:
            for offset in offsets:
                append_unique(cards[name], anchor + offset)
    for anchor in anchors:
        append_unique(cards["mirror"], MIRROR_SUM - anchor)
    cards["bridge"] = bridge_numbers(anchors)
    cards["endpoint"] = endpoint_numbers(anchors)
    return cards


def bridge_numbers(anchors: tuple[int, ...]) -> list[int]:
    out: list[int] = []
    ordered = sorted(anchors)
    for left, right in itertools.combinations(ordered, 2):
        if 1 < right - left <= 5:
            for number in range(left + 1, right):
                append_unique(out, number)
    return out


def endpoint_numbers(values: tuple[int, ...]) -> list[int]:
    out: list[int] = []
    present = set(values)
    for run in consecutive_runs(present):
        if len(run) < 2:
            continue
        append_unique(out, run[0] - 1)
        append_unique(out, run[-1] + 1)
    return out


def consecutive_runs(values: set[int]) -> list[list[int]]:
    if not values:
        return []
    runs: list[list[int]] = []
    current = [min(values)]
    for number in sorted(values)[1:]:
        if number == current[-1] + 1:
            current.append(number)
            continue
        runs.append(current)
        current = [number]
    runs.append(current)
    return runs


def relation_cards(ctx: ChoiceContext, universe: list[int]) -> dict[str, list[int]]:
    previous = set(ctx.previous)
    return {
        "prev_repeat": [number for number in universe if number in previous],
        "prev_neighbor1": [number for number in universe if near_previous(number, previous, 1)],
        "prev_neighbor2": [number for number in universe if near_previous(number, previous, 2)],
        "prev_tail10": [number for number in universe if shifted_previous(number, previous, 10)],
        "prev_tail20": [number for number in universe if shifted_previous(number, previous, 20)],
    }


def near_previous(number: int, previous: set[int], distance: int) -> bool:
    return (number - distance in previous) or (number + distance in previous)


def shifted_previous(number: int, previous: set[int], shift: int) -> bool:
    return (number - shift in previous) or (number + shift in previous)


def low_foundation(anchors: tuple[int, ...]) -> list[int]:
    return [number for number in anchors if number <= 40 or number % 10 <= 5 or number % 2 == 0]


def build_cards(ctx: ChoiceContext) -> dict[str, list[int]]:
    cards = derived_from_anchors(ctx.anchors)
    universe = unique_sequence([*ctx.anchors, *flatten(cards.values())])
    cards.update(relation_cards(ctx, universe))
    cards["original"] = list(ctx.anchors)
    cards["low_foundation"] = low_foundation(ctx.anchors)
    return cards


def unique_sequence(values: list[int]) -> list[int]:
    out: list[int] = []
    for value in values:
        append_unique(out, value)
    return out


def flatten(groups: Any) -> list[int]:
    out: list[int] = []
    for group in groups:
        out.extend(group)
    return out


def previous_shape(previous: tuple[int, ...]) -> dict[str, int]:
    tails = Counter(number % 10 for number in previous)
    run_count = sum(1 for run in consecutive_runs(set(previous)) if len(run) >= 2)
    return {
        "run_count": run_count,
        "max_tail_count": max(tails.values()) if tails else 0,
        "low_count": sum(1 for number in previous if number <= 40),
    }


def resolve_persona(persona: str, previous: tuple[int, ...]) -> str:
    if persona != "regime":
        return persona
    shape = previous_shape(previous)
    if shape["run_count"] >= RUN_HEAVY_THRESHOLD:
        return "run_avoid"
    if shape["max_tail_count"] >= TAIL_CLUSTER_THRESHOLD:
        return "tail_watch"
    if shape["low_count"] >= LOW_HEAVY_THRESHOLD:
        return "volatile"
    return "stable"


def avoid_numbers(previous: tuple[int, ...]) -> set[int]:
    out: set[int] = set()
    for run in consecutive_runs(set(previous)):
        if len(run) >= 3:
            out.update(run[1:-1])
    return out


def select_pool(ctx: ChoiceContext, route: ChoiceRoute) -> list[int]:
    cards = build_cards(ctx)
    active = resolve_persona(route.persona, ctx.previous)
    blocked = avoid_numbers(ctx.previous)
    selected: list[int] = []
    for card_name in PERSONAS[active]:
        for number in cards.get(card_name, []):
            if number in blocked:
                continue
            append_unique(selected, number)
            if len(selected) >= route.pool_size:
                return selected
    for number in unique_sequence([*ctx.anchors, *flatten(cards.values())]):
        if number in blocked:
            continue
        append_unique(selected, number)
        if len(selected) >= route.pool_size:
            return selected
    return selected


def all_tickets(pool: list[int]) -> list[tuple[int, ...]]:
    if len(pool) < TICKET_SIZE:
        return []
    return [tuple(combo) for combo in itertools.combinations(pool, TICKET_SIZE)]


def five_subsets(ticket: tuple[int, ...]) -> set[tuple[int, ...]]:
    return set(cached_five_subsets(ticket))


@lru_cache(maxsize=None)
def cached_five_subsets(ticket: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(itertools.combinations(ticket, FIVE_SIZE))


def cover_portfolio(pool: list[int], budget: int) -> list[tuple[int, ...]]:
    return list(cached_cover_portfolio(tuple(pool), budget))


@lru_cache(maxsize=None)
def cached_cover_portfolio(pool: tuple[int, ...], budget: int) -> tuple[tuple[int, ...], ...]:
    tickets = [tuple(combo) for combo in itertools.combinations(pool, TICKET_SIZE)]
    selected: list[tuple[int, ...]] = []
    used: set[tuple[int, ...]] = set()
    covered: set[tuple[int, ...]] = set()
    for _ in range(min(budget, len(tickets))):
        best = max((ticket for ticket in tickets if ticket not in used), key=lambda item: len(five_subsets(item) - covered))
        selected.append(best)
        used.add(best)
        covered.update(five_subsets(best))
    return tuple(selected)


def direct_ticket(pool: list[int]) -> list[tuple[int, ...]]:
    if len(pool) < TICKET_SIZE:
        return []
    return [tuple(pool[:TICKET_SIZE])]


def max_hits(portfolio: list[tuple[int, ...]], draw: set[int]) -> int:
    if not portfolio:
        return 0
    return max(len(set(ticket) & draw) for ticket in portfolio)


def routes() -> list[ChoiceRoute]:
    personas = ("stable", "volatile", "tail_watch", "run_avoid", "regime")
    return [
        ChoiceRoute(persona=persona, pool_size=size, budget=budget)
        for persona in personas
        for size in POOL_SIZES
        for budget in BUDGETS
    ]


def context_for_record(record: dict[str, Any], previous_map: dict[str, tuple[int, ...]]) -> ChoiceContext:
    period = str(record["period"])
    if period not in previous_map:
        raise KeyError(f"missing previous draw for period {period}")
    return ChoiceContext(anchors=as_ints(record["pool"]), previous=previous_map[period])


def evaluate(records: list[dict[str, Any]], previous_map: dict[str, tuple[int, ...]], route: ChoiceRoute) -> EvalRow:
    ge5_events = 0
    ge4_events = 0
    max_total = 0
    possible = 0
    for record in records:
        ctx = context_for_record(record, previous_map)
        pool = select_pool(ctx, route)
        draw = set(as_ints(record["draw20"]))
        possible += 1 if len(set(pool) & draw) >= GE5 else 0
        portfolio = direct_ticket(pool) if route.budget == 1 else cover_portfolio(pool, route.budget)
        value = max_hits(portfolio, draw)
        ge5_events += 1 if value >= GE5 else 0
        ge4_events += 1 if value >= GE4 else 0
        max_total += value
    return EvalRow(route, len(records), ge5_events, ge4_events, max_total / len(records), possible)


def row_payload(row: EvalRow) -> dict[str, Any]:
    return {
        "persona": row.route.persona,
        "pool_size": row.route.pool_size,
        "budget": row.route.budget,
        "periods": row.periods,
        "ge5_events": row.ge5_events,
        "ge4_events": row.ge4_events,
        "avg_max_hits": row.avg_max_hits,
        "possible_ge5": row.possible_ge5,
        "capture": row.ge5_events / row.possible_ge5 if row.possible_ge5 else 0.0,
    }


def scan(records: list[dict[str, Any]], previous_map: dict[str, tuple[int, ...]]) -> list[EvalRow]:
    rows = [evaluate(records, previous_map, route) for route in routes()]
    rows.sort(key=lambda item: (item.ge5_events, item.ge4_events, item.avg_max_hits), reverse=True)
    return rows


def split_audit(records: list[dict[str, Any]], previous_map: dict[str, tuple[int, ...]]) -> list[dict[str, Any]]:
    midpoint = len(records) // 2
    out = []
    discovery_rows = scan(records[:midpoint], previous_map)
    for budget in BUDGETS:
        candidates = [row for row in discovery_rows if row.route.budget == budget]
        selected = candidates[0].route
        out.append(
            {
                "budget": budget,
                "selected_on_discovery": row_payload(candidates[0]),
                "selected_route_on_validation": row_payload(evaluate(records[midpoint:], previous_map, selected)),
            }
        )
    return out


def run_backtest() -> dict[str, Any]:
    records = load_json(STAGE126_DATASET)["records"]
    previous_map = previous_by_period(load_history())
    rows = scan(records, previous_map)
    direct = [row for row in rows if row.route.budget == 1]
    cover = [row for row in rows if row.route.budget > 1]
    cover_by_budget = [next(row for row in cover if row.route.budget == budget) for budget in BUDGETS if budget > 1]
    prev_focus = [row for row in cover if row.route.persona != "stable"]
    prev_focus_by_budget = [next(row for row in prev_focus if row.route.budget == budget) for budget in BUDGETS if budget > 1]
    return {
        "dataset": str(STAGE126_DATASET.relative_to(ROOT)),
        "periods": len(records),
        "period_range": [records[0]["period"], records[-1]["period"]],
        "route_count": len(routes()),
        "best_direct6": [row_payload(row) for row in direct[:TOP_ROWS]],
        "best_cover": [row_payload(row) for row in cover[:TOP_ROWS]],
        "best_cover_by_budget": [row_payload(row) for row in cover_by_budget],
        "best_prev_focus": [row_payload(row) for row in prev_focus[:TOP_ROWS]],
        "best_prev_focus_by_budget": [row_payload(row) for row in prev_focus_by_budget],
        "split_audit": split_audit(records, previous_map),
    }


def current_context() -> tuple[ChoiceContext, dict[str, Any]]:
    report = load_json(STAGE140_REPORT)
    history = load_history()
    latest = history[-1].numbers
    outputs = {row["name"]: as_ints(row["numbers"]) for row in report.get("outputs", [])}
    if SOURCE_POOL_NAME not in outputs:
        raise KeyError(f"missing {SOURCE_POOL_NAME}")
    return ChoiceContext(anchors=outputs[SOURCE_POOL_NAME], previous=latest), report


def current_choices(backtest: dict[str, Any]) -> dict[str, Any]:
    ctx, report = current_context()
    selected_routes = choose_current_routes(backtest)
    choices = []
    for spec in selected_routes:
        route = spec["route"]
        pool = select_pool(ctx, route)
        portfolio = direct_ticket(pool) if route.budget == 1 else cover_portfolio(pool, route.budget)
        choices.append(
            {
                "purpose": spec["purpose"],
                "route": route_payload(route),
                "pool": format_numbers(pool),
                "tickets": [format_numbers(ticket) for ticket in portfolio],
            }
        )
    return {"target": report.get("target"), "source_pool": SOURCE_POOL_NAME, "choices": choices}


def choose_current_routes(backtest: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [{"purpose": "direct6_best", "route": route_from_payload(backtest["best_direct6"][0])}]
    for budget in (6, 10, 20):
        match = next(item for item in backtest["best_cover_by_budget"] if int(item["budget"]) == budget)
        rows.append({"purpose": f"cover_best_b{budget}", "route": route_from_payload(match)})
    for budget in (6, 10, 20):
        match = next(item for item in backtest["best_prev_focus_by_budget"] if int(item["budget"]) == budget)
        rows.append({"purpose": f"prev_focus_b{budget}", "route": route_from_payload(match)})
    return rows


def route_from_payload(row: dict[str, Any]) -> ChoiceRoute:
    return ChoiceRoute(str(row["persona"]), int(row["pool_size"]), int(row["budget"]))


def route_payload(route: ChoiceRoute) -> dict[str, Any]:
    return {"persona": route.persona, "pool_size": route.pool_size, "budget": route.budget}


def format_numbers(values: tuple[int, ...] | list[int]) -> list[str]:
    return [f"{int(value):02d}" for value in values]


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage143 — 过拟合参数反向规则卡 + 人工选择模拟",
        "",
        "## 结论",
        "",
        "过拟合参数不直接预测；它们被转成 rule cards。选号时只看上一期形态和规则触发，不做数值评分排序。",
        "",
        "## 最佳 direct6",
        "",
        "| persona | pool | ge5 | ge4 | avg | possible |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["backtest"]["best_direct6"][:6]:
        lines.append(metric_row(row))
    lines.extend(["", "## 最佳 pool+cover", "", "| persona | pool | budget | ge5 | ge4 | avg | possible |", "|---|---:|---:|---:|---:|---:|---:|"])
    for row in payload["backtest"]["best_cover"][:10]:
        lines.append(metric_row(row, include_budget=True))
    lines.extend(["", "## 最佳上一期敏感路线", "", "| persona | pool | budget | ge5 | ge4 | avg | possible |", "|---|---:|---:|---:|---:|---:|---:|"])
    for row in payload["backtest"]["best_prev_focus"][:8]:
        lines.append(metric_row(row, include_budget=True))
    lines.extend(["", "## 前后半审计", "", "| budget | 前半选中 | 后半表现 |", "|---:|---|---|"])
    for row in payload["backtest"]["split_audit"]:
        lines.append(
            f"| {row['budget']} | {short_metric(row['selected_on_discovery'])} | {short_metric(row['selected_route_on_validation'])} |"
        )
    lines.extend(["", "## 当前目标人工选择", ""])
    for choice in payload["current"]["choices"]:
        route = choice["route"]
        lines.append(f"### {choice['purpose']} · {route['persona']} pool{route['pool_size']} budget{route['budget']}")
        lines.append("")
        lines.append("池: " + " ".join(choice["pool"]))
        lines.append("")
        for ticket in choice["tickets"]:
            lines.append("- " + " ".join(ticket))
        lines.append("")
    lines.extend(
        [
            "## 边界",
            "",
            "- direct6 才是最像人工点号；pool+cover 是把人工点号转成 ge5 曝光。",
            "- 规则卡不是分数排序，但仍然有显式规则顺序；这是模拟人看图时的先后关注。",
            "- 后半验证如果掉队，就不能把前半最佳当成稳定规则。",
        ]
    )
    return "\n".join(lines) + "\n"


def metric_row(row: dict[str, Any], include_budget: bool = False) -> str:
    if include_budget:
        return (
            f"| {row['persona']} | {row['pool_size']} | {row['budget']} | {row['ge5_events']} | "
            f"{row['ge4_events']} | {row['avg_max_hits']:.3f} | {row['possible_ge5']} |"
        )
    return (
        f"| {row['persona']} | {row['pool_size']} | {row['ge5_events']} | "
        f"{row['ge4_events']} | {row['avg_max_hits']:.3f} | {row['possible_ge5']} |"
    )


def short_metric(row: dict[str, Any]) -> str:
    return f"{row['persona']} p{row['pool_size']} b{row['budget']} ge5={row['ge5_events']} ge4={row['ge4_events']}"


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    backtest = run_backtest()
    payload = {
        "stage": "stage143_latent_human_choice_simulator",
        "status": "research_human_switch_rules",
        "backtest": backtest,
        "current": current_choices(backtest),
    }
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps(payload["backtest"], ensure_ascii=False, indent=2)[:5000])
    print(f"\nwrote {RESULTS_PATH.relative_to(ROOT)}")
    print(f"wrote {SUMMARY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
