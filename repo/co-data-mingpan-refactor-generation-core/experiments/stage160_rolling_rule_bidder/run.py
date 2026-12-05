#!/usr/bin/env python3
"""Stage160: rolling two-main rule bidder with near-miss memory boosts."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
STAGE155_RUN = ROOT / "experiments" / "stage155_offset_avg_dual_main" / "run.py"
STAGE_DIR = ROOT / "experiments" / "stage160_rolling_rule_bidder"
REPORT_PATH = STAGE_DIR / "rolling_rule_bidder.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

WARMUP_PERIODS = 8
RECENT_WINDOW = 6
TOP_TICKETS = 2
SOURCE_SOFT_TRIGGER = 4
SOURCE_SHIFT_TRIGGER = 3
NEAR_MISS_TRIGGER = 2
SCORE_AVG_WEIGHT = 10.0
SCORE_GE3_WEIGHT = 1.4
SCORE_GE4_WEIGHT = 3.0
SCORE_RECENT_WEIGHT = 2.0
MEMORY_SOFT_BOOST = 5.0
MEMORY_SHIFT_BOOST = 4.0
MEMORY_NEAR_BOOST = 2.0

SOURCE_SELECTORS = ("source:mingpan", "source:data", "source:fusion", "source:residual_attention")
RANK_SELECTORS = ("rank:1", "rank:2", "rank:3", "rank:4")
VARIANTS = (
    "base",
    "minus1",
    "plus1",
    "minus2",
    "plus2",
    "prev_touch_pull",
    "prev_gap_push",
    "tail_minus10",
    "tail_plus10",
    "low_minus_high_plus",
    "low_plus_high_minus",
    "odd_minus_even_plus",
    "odd_plus_even_minus",
)


@dataclass(frozen=True)
class Signature:
    selector: str
    variant: str

    @property
    def name(self) -> str:
        return f"{self.selector}|{self.variant}"


@dataclass(frozen=True)
class PeriodCase:
    period: str
    variants: list[Any]
    actual: set[int]


@dataclass(frozen=True)
class ScoreContext:
    signatures: list[Signature]
    train: list[PeriodCase]
    target: PeriodCase
    previous: dict[str, dict[str, int]]
    mode: str


@dataclass
class SelectionState:
    chosen: list[tuple[float, Signature, Any]]
    used_sources: set[str]
    used_numbers: set[tuple[int, ...]]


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
    return [
        PeriodCase(row["period"], stage155.period_variants(row, actuals), set(actuals[row["period"]]["numbers"]))
        for row in reports
    ]


def signatures() -> list[Signature]:
    return [Signature(selector, variant) for selector in [*SOURCE_SELECTORS, *RANK_SELECTORS] for variant in VARIANTS]


def source_order(variants: list[Any]) -> list[str]:
    bases = [item for item in variants if item.variant == "base"]
    ordered = sorted(bases, key=lambda item: (item.source_rank, -float(item.declared_avg), item.source))
    return [item.source for item in ordered]


def selector_source(selector: str, variants: list[Any]) -> str | None:
    if selector.startswith("source:"):
        return selector.split(":", 1)[1]
    rank = int(selector.split(":", 1)[1]) - 1
    ordered = source_order(variants)
    return ordered[rank] if 0 <= rank < len(ordered) else None


def apply_signature(signature: Signature, variants: list[Any]) -> Any | None:
    source = selector_source(signature.selector, variants)
    if source is None:
        return None
    for item in variants:
        if item.source == source and item.variant == signature.variant:
            return item
    return None


def hit_count(ticket: Any, actual: set[int]) -> int:
    return len(set(ticket.numbers) & actual)


def base_by_source(case: PeriodCase) -> dict[str, Any]:
    return {item.source: item for item in case.variants if item.variant == "base"}


def soft_hits(stage155: Any, ticket: Any, actual: set[int]) -> int:
    soft: set[int] = set()
    for number in ticket.numbers:
        soft.add(number)
        soft.add(stage155.shift_number(number, -1))
        soft.add(stage155.shift_number(number, 1))
    return len(soft & actual)


def previous_error(stage155: Any, case: PeriodCase) -> dict[str, dict[str, int]]:
    rows: dict[str, dict[str, int]] = {}
    for source, ticket in base_by_source(case).items():
        exact = hit_count(ticket, case.actual)
        soft = soft_hits(stage155, ticket, case.actual)
        minus = len({stage155.shift_number(number, -1) for number in ticket.numbers} & case.actual)
        plus = len({stage155.shift_number(number, 1) for number in ticket.numbers} & case.actual)
        rows[source] = {
            "exact": exact,
            "near_only": max(0, soft - exact),
            "soft": soft,
            "minus1": minus,
            "plus1": plus,
        }
    return rows


def signature_stats(signature: Signature, cases: list[PeriodCase]) -> dict[str, float]:
    hits: list[int] = []
    for case in cases:
        ticket = apply_signature(signature, case.variants)
        if ticket is not None:
            hits.append(hit_count(ticket, case.actual))
    recent = hits[-RECENT_WINDOW:]
    return {
        "avg": statistics.mean(hits) if hits else 0.0,
        "recent_avg": statistics.mean(recent) if recent else 0.0,
        "ge3": float(sum(value >= 3 for value in hits)),
        "ge4": float(sum(value >= 4 for value in hits)),
        "periods": float(len(hits)),
    }


def base_score(stats: dict[str, float]) -> float:
    return (
        stats["avg"] * SCORE_AVG_WEIGHT
        + stats["ge3"] * SCORE_GE3_WEIGHT
        + stats["ge4"] * SCORE_GE4_WEIGHT
        + stats["recent_avg"] * SCORE_RECENT_WEIGHT
    )


def memory_boost(signature: Signature, previous: dict[str, dict[str, int]]) -> float:
    source = signature.selector.removeprefix("source:")
    stats = previous.get(source)
    if signature.selector.startswith("rank:") or stats is None:
        return 0.0
    boost = 0.0
    if signature.variant == "minus1" and stats["minus1"] >= SOURCE_SHIFT_TRIGGER:
        boost += MEMORY_SHIFT_BOOST
    if signature.variant == "plus1" and stats["plus1"] >= SOURCE_SHIFT_TRIGGER:
        boost += MEMORY_SHIFT_BOOST
    if signature.variant in {"minus1", "prev_touch_pull"} and stats["soft"] >= SOURCE_SOFT_TRIGGER:
        boost += MEMORY_SOFT_BOOST
    if signature.variant == "prev_touch_pull" and stats["near_only"] >= NEAR_MISS_TRIGGER:
        boost += MEMORY_NEAR_BOOST
    return boost


def choose_tickets(scored: list[tuple[float, Signature, Any]]) -> list[tuple[float, Signature, Any]]:
    state = SelectionState([], set(), set())
    add_ranked_tickets(state, scored, TOP_TICKETS)
    return state.chosen


def add_ranked_tickets(state: SelectionState, scored: list[tuple[float, Signature, Any]], limit: int) -> None:
    for score, signature, ticket in sorted(scored, key=lambda row: (-row[0], row[1].name)):
        number_key = tuple(ticket.numbers)
        if ticket.source in state.used_sources or number_key in state.used_numbers:
            continue
        state.chosen.append((score, signature, ticket))
        state.used_sources.add(ticket.source)
        state.used_numbers.add(number_key)
        if len(state.chosen) == limit:
            return


def choose_hybrid(
    avg_scored: list[tuple[float, Signature, Any]],
    memory_scored: list[tuple[float, Signature, Any]],
) -> list[tuple[float, Signature, Any]]:
    state = SelectionState([], set(), set())
    add_ranked_tickets(state, avg_scored, 1)
    add_ranked_tickets(state, memory_scored, TOP_TICKETS)
    return state.chosen


def roll_strategy(stage155: Any, cases: list[PeriodCase], mode: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    all_signatures = signatures()
    for index in range(WARMUP_PERIODS, len(cases)):
        train = cases[:index]
        target = cases[index]
        previous = previous_error(stage155, cases[index - 1])
        context = ScoreContext(all_signatures, train, target, previous, mode)
        chosen = select_strategy_tickets(context)
        rows.append(strategy_row(target, chosen))
    return {"summary": summarize(rows), "rows": rows}


def select_strategy_tickets(context: ScoreContext) -> list[tuple[float, Signature, Any]]:
    if context.mode == "hybrid_avg_memory":
        avg_context = ScoreContext(context.signatures, context.train, context.target, context.previous, "avg")
        memory_context = ScoreContext(context.signatures, context.train, context.target, context.previous, "memory_boost")
        avg_scored = score_target(avg_context)
        memory_scored = score_target(memory_context)
        return choose_hybrid(avg_scored, memory_scored)
    scored = score_target(context)
    return choose_tickets(scored)


def score_target(context: ScoreContext) -> list[tuple[float, Signature, Any]]:
    scored: list[tuple[float, Signature, Any]] = []
    for signature in context.signatures:
        ticket = apply_signature(signature, context.target.variants)
        if ticket is None:
            continue
        stats = signature_stats(signature, context.train)
        score = base_score(stats)
        if context.mode == "memory_boost":
            score += memory_boost(signature, context.previous)
        if context.mode == "recent_avg":
            score += stats["recent_avg"] * SCORE_AVG_WEIGHT
        scored.append((score, signature, ticket))
    return scored


def strategy_row(case: PeriodCase, chosen: list[tuple[float, Signature, Any]]) -> dict[str, Any]:
    tickets = []
    hits = []
    for score, signature, ticket in chosen:
        hit = hit_count(ticket, case.actual)
        hits.append(hit)
        tickets.append(ticket_payload((score, signature, ticket), hit))
    return {"period": case.period, "tickets": tickets, "max_hits": max(hits, default=0)}


def ticket_payload(scored: tuple[float, Signature, Any], hits: int) -> dict[str, Any]:
    score, signature, ticket = scored
    return {
        "signature": signature.name,
        "source": ticket.source,
        "variant": ticket.variant,
        "copy_text": " ".join(f"{number:02d}" for number in ticket.numbers),
        "score": round(score, 4),
        "hits": hits,
        "declared_avg": round(float(ticket.declared_avg), 4),
        "prev_overlap": ticket.prev_overlap,
        "prev_neighbor1": ticket.prev_neighbor1,
    }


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


def candidate_ceiling(cases: list[PeriodCase]) -> dict[str, Any]:
    rows = []
    for case in cases[WARMUP_PERIODS:]:
        tickets = [item for item in case.variants if item.variant in VARIANTS]
        ranked = sorted(tickets, key=lambda item: (-hit_count(item, case.actual), item.source, item.variant))
        top = ranked[:TOP_TICKETS]
        rows.append(
            {
                "period": case.period,
                "max_hits": max([hit_count(item, case.actual) for item in top], default=0),
                "tickets": [
                    {
                        "source": item.source,
                        "variant": item.variant,
                        "copy_text": " ".join(f"{number:02d}" for number in item.numbers),
                        "hits": hit_count(item, case.actual),
                    }
                    for item in top
                ],
            }
        )
    return {"summary": summarize(rows), "rows": rows}


def latest_error_snapshot(stage155: Any, cases: list[PeriodCase]) -> dict[str, Any]:
    latest = cases[-1]
    return {"period": latest.period, "sources": previous_error(stage155, latest)}


def build_payload(stage155: Any, cases: list[PeriodCase]) -> dict[str, Any]:
    strategies = {
        "rolling_avg_bid": roll_strategy(stage155, cases, "avg"),
        "rolling_recent_avg_bid": roll_strategy(stage155, cases, "recent_avg"),
        "rolling_memory_boost_bid": roll_strategy(stage155, cases, "memory_boost"),
        "rolling_hybrid_avg_memory": roll_strategy(stage155, cases, "hybrid_avg_memory"),
    }
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "periods": [case.period for case in cases],
        "warmup_periods": WARMUP_PERIODS,
        "signature_count": len(signatures()),
        "strategies": strategies,
        "candidate_ceiling": candidate_ceiling(cases),
        "latest_error_snapshot": latest_error_snapshot(stage155, cases),
    }


def ticket_text(row: dict[str, Any]) -> str:
    return " / ".join(f"{ticket['copy_text']}({ticket['hits']})" for ticket in row["tickets"])


def strategy_rank(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    items = list(payload["strategies"].items())
    return sorted(items, key=lambda item: (-item[1]["summary"]["avg_max_hits"], -item[1]["summary"]["ge4"], item[0]))


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage160 Rolling Rule Bidder",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- periods: {len(payload['periods'])} / warmup={payload['warmup_periods']}",
        f"- signature_count: {payload['signature_count']}",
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
    ceiling = payload["candidate_ceiling"]
    lines.extend(
        [
            "",
            "## Candidate Pool Ceiling",
            "",
            f"- avg_max_hits: {ceiling['summary']['avg_max_hits']:.4f}",
            f"- ge3/ge4/ge5: {ceiling['summary']['ge3']} / {ceiling['summary']['ge4']} / {ceiling['summary']['ge5']}",
            f"- latest ceiling tickets: {ticket_text(ceiling['rows'][-1])}",
            "",
            "## Recent Rows",
            "",
            "| period | avg bid | memory bid | max(avg/memory) |",
            "|---|---|---|---:|",
        ]
    )
    avg_rows = payload["strategies"]["rolling_avg_bid"]["rows"]
    memory_rows = payload["strategies"]["rolling_memory_boost_bid"]["rows"]
    for avg_row, memory_row in list(zip(avg_rows, memory_rows))[-8:]:
        best = max(int(avg_row["max_hits"]), int(memory_row["max_hits"]))
        lines.append(f"| {avg_row['period']} | {ticket_text(avg_row)} | {ticket_text(memory_row)} | {best} |")
    lines.extend(
        [
            "",
            "## Latest Error Snapshot",
            "",
            "```json",
            json.dumps(payload["latest_error_snapshot"], ensure_ascii=False, indent=2),
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    stage155 = load_stage155()
    cases = load_cases(stage155)
    payload = build_payload(stage155, cases)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
