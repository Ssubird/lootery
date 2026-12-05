#!/usr/bin/env python3
"""Stage162: transformed previous-repeat channel plus offset-correction channel."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
STAGE155_RUN = ROOT / "experiments" / "stage155_offset_avg_dual_main" / "run.py"
STAGE_DIR = ROOT / "experiments" / "stage162_repeat_offset_dual_channel"
REPORT_PATH = STAGE_DIR / "repeat_offset_dual_channel.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

WARMUP_PERIODS = 8
TOP_TICKETS = 2
RECENT_LIMIT = 8
REPEAT_OVERLAP_WEIGHT = 5.0
REPEAT_NEAR_WEIGHT = 1.0
OFFSET_NEAR_WEIGHT = 2.0
OFFSET_OVERLAP_WEIGHT = 1.0
GENERIC_OVERLAP_WEIGHT = 3.0
RANK_PENALTY = 0.2

REPEAT_VARIANTS = {"base", "prev_touch_pull", "prev_gap_push"}
OFFSET_BONUS = {
    ("fusion", "minus1"): 8.0,
    ("data", "minus1"): 5.0,
    ("residual_attention", "prev_gap_push"): 4.0,
    ("data", "minus2"): 3.0,
    ("mingpan", "minus1"): 2.0,
}
SOURCE_PRIORITY = {"mingpan": 5.0, "fusion": 4.0, "residual_attention": 3.0, "data": 2.0}


@dataclass(frozen=True)
class TicketInfo:
    period: str
    source: str
    variant: str
    numbers: tuple[int, ...]
    hits: int
    declared_avg: float
    source_rank: int
    base_prev_overlap: int
    base_prev_neighbor: int
    ticket_prev_overlap: int
    ticket_prev_neighbor: int


@dataclass(frozen=True)
class PeriodCase:
    period: str
    tickets: list[TicketInfo]


@dataclass(frozen=True)
class TicketBuildContext:
    stage155: Any
    period: str
    actual: set[int]
    previous: set[int]


@dataclass
class SelectionState:
    tickets: list[TicketInfo]
    used_sources: set[str]
    used_numbers: set[tuple[int, ...]]
    limit: int


Selector = Callable[[PeriodCase], list[TicketInfo]]


def load_stage155() -> Any:
    spec = importlib.util.spec_from_file_location("stage155_offset_avg_dual_main", STAGE155_RUN)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {STAGE155_RUN}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_cases(stage155: Any) -> list[PeriodCase]:
    actuals = stage155.load_actuals()
    reports = stage155.load_reports(actuals)
    cases: list[PeriodCase] = []
    previous_actual: set[int] = set()
    for report in reports:
        period = report["period"]
        actual = set(actuals[period]["numbers"])
        variants = stage155.period_variants(report, actuals)
        context = TicketBuildContext(stage155, period, actual, previous_actual)
        tickets = [ticket_info(item, context) for item in variants]
        cases.append(PeriodCase(period, tickets))
        previous_actual = actual
    return cases


def ticket_info(item: Any, context: TicketBuildContext) -> TicketInfo:
    numbers = tuple(int(number) for number in item.numbers)
    number_set = set(numbers)
    return TicketInfo(
        period=context.period,
        source=item.source,
        variant=item.variant,
        numbers=numbers,
        hits=len(number_set & context.actual),
        declared_avg=float(item.declared_avg),
        source_rank=int(item.source_rank),
        base_prev_overlap=int(item.prev_overlap),
        base_prev_neighbor=int(item.prev_neighbor1),
        ticket_prev_overlap=len(number_set & context.previous),
        ticket_prev_neighbor=ticket_neighbor_count(context.stage155, numbers, context.previous),
    )


def ticket_neighbor_count(stage155: Any, numbers: tuple[int, ...], previous: set[int]) -> int:
    return sum(stage155.shift_number(number, -1) in previous or stage155.shift_number(number, 1) in previous for number in numbers)


def repeat_score(ticket: TicketInfo) -> float:
    if ticket.variant not in REPEAT_VARIANTS:
        return -1.0
    return (
        ticket.ticket_prev_overlap * REPEAT_OVERLAP_WEIGHT
        + ticket.ticket_prev_neighbor * REPEAT_NEAR_WEIGHT
        + ticket.declared_avg
        + SOURCE_PRIORITY.get(ticket.source, 0.0)
        - ticket.source_rank * RANK_PENALTY
    )


def offset_score(ticket: TicketInfo) -> float:
    bonus = OFFSET_BONUS.get((ticket.source, ticket.variant))
    if bonus is None:
        return -1.0
    return (
        bonus
        + ticket.ticket_prev_neighbor * OFFSET_NEAR_WEIGHT
        + ticket.ticket_prev_overlap * OFFSET_OVERLAP_WEIGHT
        + ticket.declared_avg
        - ticket.source_rank * RANK_PENALTY
    )


def generic_score(ticket: TicketInfo) -> float:
    return ticket.ticket_prev_overlap * GENERIC_OVERLAP_WEIGHT + ticket.ticket_prev_neighbor + ticket.declared_avg


def select_repeat_offset(case: PeriodCase) -> list[TicketInfo]:
    state = SelectionState([], set(), set(), 1)
    add_best(state, case.tickets, repeat_score)
    state.limit = TOP_TICKETS
    add_best(state, case.tickets, offset_score)
    add_best(state, case.tickets, generic_score)
    return state.tickets


def select_repeat_top2(case: PeriodCase) -> list[TicketInfo]:
    state = SelectionState([], set(), set(), TOP_TICKETS)
    add_best(state, case.tickets, repeat_score)
    add_best(state, case.tickets, generic_score)
    return state.tickets


def select_offset_top2(case: PeriodCase) -> list[TicketInfo]:
    state = SelectionState([], set(), set(), TOP_TICKETS)
    add_best(state, case.tickets, offset_score)
    add_best(state, case.tickets, generic_score)
    return state.tickets


def select_overlap_top2(case: PeriodCase) -> list[TicketInfo]:
    state = SelectionState([], set(), set(), TOP_TICKETS)
    add_best(state, case.tickets, generic_score)
    return state.tickets


def select_avg_base_top2(case: PeriodCase) -> list[TicketInfo]:
    bases = [ticket for ticket in case.tickets if ticket.variant == "base"]
    state = SelectionState([], set(), set(), TOP_TICKETS)
    add_best(state, bases, lambda ticket: ticket.declared_avg - ticket.source_rank * RANK_PENALTY)
    return state.tickets


def add_best(state: SelectionState, candidates: list[TicketInfo], scorer: Callable[[TicketInfo], float]) -> None:
    if len(state.tickets) >= state.limit:
        return
    scored = [(scorer(ticket), ticket) for ticket in candidates]
    for score, ticket in sorted(scored, key=lambda row: (-row[0], row[1].source, row[1].variant)):
        if score < 0 or ticket.source in state.used_sources or ticket.numbers in state.used_numbers:
            continue
        state.tickets.append(ticket)
        state.used_sources.add(ticket.source)
        state.used_numbers.add(ticket.numbers)
        if len(state.tickets) >= state.limit:
            return


def strategy_defs() -> dict[str, Selector]:
    return {
        "repeat_offset_dual": select_repeat_offset,
        "repeat_top2": select_repeat_top2,
        "offset_top2": select_offset_top2,
        "overlap_top2": select_overlap_top2,
        "avg_base_top2": select_avg_base_top2,
    }


def evaluate_strategy(cases: list[PeriodCase], selector: Selector) -> dict[str, Any]:
    rows = []
    for case in cases[WARMUP_PERIODS:]:
        tickets = selector(case)
        rows.append({"period": case.period, "tickets": [asdict(ticket) for ticket in tickets], "max_hits": max_hits(tickets)})
    return {"summary": summarize(rows), "rows": rows}


def max_hits(tickets: list[TicketInfo]) -> int:
    return max([ticket.hits for ticket in tickets], default=0)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [int(row["max_hits"]) for row in rows]
    return {
        "periods": len(values),
        "avg_max_hits": round(statistics.mean(values), 4) if values else 0.0,
        "ge2": sum(value >= 2 for value in values),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "exact": {str(value): values.count(value) for value in range(6)},
    }


def bucket_stats(cases: list[PeriodCase], attr: str) -> list[dict[str, Any]]:
    grouped: dict[int, list[int]] = {}
    for case in cases[1:]:
        for ticket in case.tickets:
            grouped.setdefault(int(getattr(ticket, attr)), []).append(ticket.hits)
    return [bucket_row(value, hits) for value, hits in sorted(grouped.items())]


def bucket_row(value: int, hits: list[int]) -> dict[str, Any]:
    return {
        "bucket": value,
        "count": len(hits),
        "avg_hits": round(statistics.mean(hits), 4),
        "ge3": sum(hit >= 3 for hit in hits),
        "ge4": sum(hit >= 4 for hit in hits),
    }


def latest_interesting(cases: list[PeriodCase]) -> list[dict[str, Any]]:
    latest = cases[-1]
    rows = [
        ticket
        for ticket in latest.tickets
        if ticket.ticket_prev_overlap >= 3 or ticket.ticket_prev_neighbor >= 4 or ticket.hits >= 3
    ]
    ranked = sorted(rows, key=lambda item: (-item.hits, -item.ticket_prev_overlap, -item.ticket_prev_neighbor, item.source))
    return [asdict(ticket) for ticket in ranked[:20]]


def build_payload(cases: list[PeriodCase]) -> dict[str, Any]:
    strategies = {name: evaluate_strategy(cases, selector) for name, selector in strategy_defs().items()}
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "periods": [case.period for case in cases],
        "warmup_periods": WARMUP_PERIODS,
        "strategies": strategies,
        "ticket_prev_overlap_buckets": bucket_stats(cases, "ticket_prev_overlap"),
        "ticket_prev_neighbor_buckets": bucket_stats(cases, "ticket_prev_neighbor"),
        "latest_interesting": latest_interesting(cases),
    }


def strategy_rank(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    rows = list(payload["strategies"].items())
    return sorted(rows, key=lambda item: (-item[1]["summary"]["avg_max_hits"], -item[1]["summary"]["ge4"], item[0]))


def ticket_text(row: dict[str, Any]) -> str:
    return " / ".join(
        f"{ticket['copy_text'] if 'copy_text' in ticket else fmt(ticket['numbers'])}({ticket['hits']})"
        for ticket in row["tickets"]
    )


def fmt(numbers: list[int] | tuple[int, ...]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def bucket_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["| bucket | count | avg | ge3 | ge4 |", "|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['bucket']} | {row['count']} | {row['avg_hits']:.4f} | {row['ge3']} | {row['ge4']} |")
    return lines


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage162 Repeat Offset Dual Channel",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- periods: {len(payload['periods'])} / warmup={payload['warmup_periods']}",
        "",
        "## Strategy Ranking",
        "",
        "| strategy | avg | ge3 | ge4 | latest tickets |",
        "|---|---:|---:|---:|---|",
    ]
    for name, result in strategy_rank(payload):
        summary = result["summary"]
        latest = result["rows"][-1]
        lines.append(
            f"| {name} | {summary['avg_max_hits']:.4f} | {summary['ge3']} | "
            f"{summary['ge4']} | {ticket_text(latest)} |"
        )
    lines.extend(["", "## Ticket Previous Overlap Buckets", "", *bucket_table(payload["ticket_prev_overlap_buckets"])])
    lines.extend(["", "## Ticket Previous Neighbor Buckets", "", *bucket_table(payload["ticket_prev_neighbor_buckets"])])
    lines.extend(["", "## Recent Rows", "", "| period | repeat_offset_dual | avg_base_top2 | max |", "|---|---|---|---:|"])
    dual_rows = payload["strategies"]["repeat_offset_dual"]["rows"]
    avg_rows = payload["strategies"]["avg_base_top2"]["rows"]
    for dual, avg in list(zip(dual_rows, avg_rows))[-RECENT_LIMIT:]:
        best = max(int(dual["max_hits"]), int(avg["max_hits"]))
        lines.append(f"| {dual['period']} | {ticket_text(dual)} | {ticket_text(avg)} | {best} |")
    lines.extend(["", "## Latest Interesting Candidates", "", "| source | variant | ticket | hit | prev_overlap | prev_neighbor |", "|---|---|---|---:|---:|---:|"])
    for ticket in payload["latest_interesting"]:
        lines.append(
            f"| {ticket['source']} | {ticket['variant']} | {fmt(ticket['numbers'])} | "
            f"{ticket['hits']} | {ticket['ticket_prev_overlap']} | {ticket['ticket_prev_neighbor']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    stage155 = load_stage155()
    cases = load_cases(stage155)
    payload = build_payload(cases)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
