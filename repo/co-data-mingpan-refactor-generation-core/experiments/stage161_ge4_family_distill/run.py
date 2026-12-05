#!/usr/bin/env python3
"""Stage161: distill ge4 oracle candidates into compact human-readable rules."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
STAGE155_RUN = ROOT / "experiments" / "stage155_offset_avg_dual_main" / "run.py"
STAGE_DIR = ROOT / "experiments" / "stage161_ge4_family_distill"
REPORT_PATH = STAGE_DIR / "ge4_family_distill.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

WARMUP_PERIODS = 8
TOP_TICKETS = 2
HOT_NEIGHBOR = 3
HOT_OVERLAP = 3
RECENT_LIMIT = 8
DECLARED_WEIGHT = 1.35
RANK_PENALTY = 0.25
HOT_BONUS = 2.0
SOURCE_BONUS = 1.0
VARIANT_BONUS = 1.0

GE4_FAMILY: dict[str, tuple[str, ...]] = {
    "residual_attention": ("prev_gap_push", "base", "plus1", "odd_minus_even_plus", "odd_plus_even_minus"),
    "mingpan": ("prev_touch_pull", "minus1", "prev_gap_push"),
    "fusion": ("minus1",),
    "data": ("minus1", "minus2"),
}

LATEST_SHAPE_PRIORITY = (
    ("mingpan", "prev_touch_pull"),
    ("fusion", "minus1"),
    ("residual_attention", "prev_gap_push"),
    ("data", "minus1"),
    ("data", "minus2"),
)


@dataclass(frozen=True)
class PeriodCase:
    period: str
    variants: list[Any]
    actual: set[int]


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


def hit_count(ticket: Any, actual: set[int]) -> int:
    return len(set(ticket.numbers) & actual)


def hot_score(ticket: Any) -> int:
    return int(ticket.prev_neighbor1 >= HOT_NEIGHBOR) + int(ticket.prev_overlap >= HOT_OVERLAP)


def pick_variant(variants: list[Any], source: str, variant: str) -> Any | None:
    for item in variants:
        if item.source == source and item.variant == variant:
            return item
    return None


def family_candidates(case: PeriodCase) -> list[Any]:
    rows: list[Any] = []
    for source, variants in GE4_FAMILY.items():
        for variant in variants:
            item = pick_variant(case.variants, source, variant)
            if item is not None:
                rows.append(item)
    return rows


def candidate_score(ticket: Any, mode: str) -> float:
    score = float(ticket.declared_avg) * DECLARED_WEIGHT - float(ticket.source_rank) * RANK_PENALTY
    score += hot_score(ticket) * HOT_BONUS
    if ticket.source in {"fusion", "residual_attention"}:
        score += SOURCE_BONUS
    if ticket.variant in {"minus1", "prev_touch_pull", "prev_gap_push"}:
        score += VARIANT_BONUS
    if mode == "strict_hot" and hot_score(ticket) == 0:
        return -1.0
    return score


def choose_ranked(candidates: list[Any], mode: str) -> list[Any]:
    chosen: list[Any] = []
    used_sources: set[str] = set()
    used_numbers: set[tuple[int, ...]] = set()
    ranked = sorted(candidates, key=lambda item: (-candidate_score(item, mode), item.source, item.variant))
    for item in ranked:
        number_key = tuple(item.numbers)
        if candidate_score(item, mode) < 0 or item.source in used_sources or number_key in used_numbers:
            continue
        chosen.append(item)
        used_sources.add(item.source)
        used_numbers.add(number_key)
        if len(chosen) == TOP_TICKETS:
            return chosen
    return chosen


def choose_latest_shape(case: PeriodCase) -> list[Any]:
    chosen: list[Any] = []
    used_sources: set[str] = set()
    used_numbers: set[tuple[int, ...]] = set()
    for source, variant in LATEST_SHAPE_PRIORITY:
        item = pick_variant(case.variants, source, variant)
        if item is None or item.source in used_sources:
            continue
        if tuple(item.numbers) in used_numbers:
            continue
        if item.source in {"mingpan", "fusion"} and hot_score(item) == 0:
            continue
        chosen.append(item)
        used_sources.add(item.source)
        used_numbers.add(tuple(item.numbers))
        if len(chosen) == TOP_TICKETS:
            return chosen
    return choose_ranked(family_candidates(case), "family")


def choose_fixed(case: PeriodCase, name: str) -> list[Any]:
    pairs = {
        "fixed_mingpan_touch_fusion_minus1": (("mingpan", "prev_touch_pull"), ("fusion", "minus1")),
        "fixed_residual_gap_fusion_minus1": (("residual_attention", "prev_gap_push"), ("fusion", "minus1")),
        "fixed_mingpan_touch_residual_gap": (("mingpan", "prev_touch_pull"), ("residual_attention", "prev_gap_push")),
    }[name]
    return [item for pair in pairs if (item := pick_variant(case.variants, pair[0], pair[1])) is not None]


def choose_strategy(case: PeriodCase, name: str) -> list[Any]:
    if name == "family_ranked":
        return choose_ranked(family_candidates(case), "family")
    if name == "family_strict_hot":
        return choose_ranked(family_candidates(case), "strict_hot")
    if name == "latest_shape_priority":
        return choose_latest_shape(case)
    return choose_fixed(case, name)


def ticket_payload(ticket: Any, actual: set[int]) -> dict[str, Any]:
    return {
        "source": ticket.source,
        "variant": ticket.variant,
        "copy_text": " ".join(f"{number:02d}" for number in ticket.numbers),
        "hits": hit_count(ticket, actual),
        "declared_avg": round(float(ticket.declared_avg), 4),
        "source_rank": ticket.source_rank,
        "prev_overlap": ticket.prev_overlap,
        "prev_neighbor1": ticket.prev_neighbor1,
    }


def evaluate_strategy(cases: list[PeriodCase], name: str) -> dict[str, Any]:
    rows = []
    for case in cases[WARMUP_PERIODS:]:
        tickets = choose_strategy(case, name)
        ticket_rows = [ticket_payload(ticket, case.actual) for ticket in tickets]
        rows.append({"period": case.period, "tickets": ticket_rows, "max_hits": max_hits(ticket_rows)})
    return {"summary": summarize(rows), "rows": rows}


def max_hits(rows: list[dict[str, Any]]) -> int:
    return max([int(row["hits"]) for row in rows], default=0)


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


def oracle_ge4_rows(cases: list[PeriodCase]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        scored = sorted(family_candidates(case), key=lambda item: (-hit_count(item, case.actual), item.source))
        best = scored[0] if scored else None
        if best is None or hit_count(best, case.actual) < 4:
            continue
        rows.append({"period": case.period, "tickets": [ticket_payload(item, case.actual) for item in scored[:4]]})
    return rows


def build_payload(cases: list[PeriodCase]) -> dict[str, Any]:
    names = [
        "family_ranked",
        "family_strict_hot",
        "latest_shape_priority",
        "fixed_mingpan_touch_fusion_minus1",
        "fixed_residual_gap_fusion_minus1",
        "fixed_mingpan_touch_residual_gap",
    ]
    strategies = {name: evaluate_strategy(cases, name) for name in names}
    oracle_rows = oracle_ge4_rows(cases)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "periods": [case.period for case in cases],
        "warmup_periods": WARMUP_PERIODS,
        "family": GE4_FAMILY,
        "strategies": strategies,
        "oracle_ge4_rows": oracle_rows,
        "oracle_distribution": oracle_distribution(oracle_rows),
    }


def oracle_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    source_variant: Counter[str] = Counter()
    hot_flags: Counter[str] = Counter()
    for row in rows:
        for ticket in row["tickets"]:
            if int(ticket["hits"]) < 4:
                continue
            source_variant[f"{ticket['source']}|{ticket['variant']}"] += 1
            hot_flags[f"neighbor{ticket['prev_neighbor1']}_overlap{ticket['prev_overlap']}"] += 1
    return {"source_variant": dict(source_variant), "hot_flags": dict(hot_flags)}


def strategy_rank(payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    rows = list(payload["strategies"].items())
    return sorted(rows, key=lambda item: (-item[1]["summary"]["ge4"], -item[1]["summary"]["avg_max_hits"], item[0]))


def ticket_text(row: dict[str, Any]) -> str:
    return " / ".join(f"{ticket['copy_text']}({ticket['hits']})" for ticket in row["tickets"])


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage161 GE4 Family Distill",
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
    lines.extend(
        [
            "",
            "## Oracle GE4 Distribution",
            "",
            "```json",
            json.dumps(payload["oracle_distribution"], ensure_ascii=False, indent=2),
            "```",
            "",
            "## Recent Rows",
            "",
            "| period | latest_shape_priority | family_strict_hot | max |",
            "|---|---|---|---:|",
        ]
    )
    latest_rows = payload["strategies"]["latest_shape_priority"]["rows"]
    strict_rows = payload["strategies"]["family_strict_hot"]["rows"]
    for latest_row, strict_row in list(zip(latest_rows, strict_rows))[-RECENT_LIMIT:]:
        best = max(int(latest_row["max_hits"]), int(strict_row["max_hits"]))
        lines.append(f"| {latest_row['period']} | {ticket_text(latest_row)} | {ticket_text(strict_row)} | {best} |")
    lines.extend(
        [
            "",
            "## Oracle GE4 Rows",
            "",
            "| period | top family candidates |",
            "|---|---|",
        ]
    )
    for row in payload["oracle_ge4_rows"]:
        lines.append(f"| {row['period']} | {ticket_text(row)} |")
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
