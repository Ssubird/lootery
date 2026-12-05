#!/usr/bin/env python3
"""Stage155: offset-1 and avg-ranked dual main-ticket experiments."""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DIR = ROOT / "reports" / "archive"
HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
STAGE_DIR = ROOT / "experiments" / "stage155_offset_avg_dual_main"
REPORT_PATH = STAGE_DIR / "offset_avg_dual_main.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

FIELD_MIN = 1
FIELD_MAX = 80
LOW_CUTOFF = 40
TICKET_SIZE = 5
TOP_TICKETS = 2
MIN_HISTORY_PERIODS = 5
RECENT_LIMIT = 8

EXTERNAL_SETTLED_OVERRIDES: dict[str, dict[str, Any]] = {
    "2026156": {
        "date": "2026-06-15",
        "numbers": [2, 5, 9, 11, 16, 17, 19, 27, 39, 48, 49, 54, 62, 63, 66, 69, 70, 71, 73, 76],
        "source": "web: 快乐8 2026156 开奖号码查询结果",
    }
}


@dataclass(frozen=True)
class SourceTicket:
    period: str
    source: str
    label: str
    numbers: tuple[int, ...]
    declared_avg: float
    declared_ge5: int
    rank: int


@dataclass(frozen=True)
class VariantTicket:
    period: str
    source: str
    label: str
    variant: str
    variant_label: str
    numbers: tuple[int, ...]
    declared_avg: float
    declared_ge5: int
    source_rank: int
    prev_overlap: int
    prev_neighbor1: int
    low_count: int


VariantFn = Callable[[tuple[int, ...], set[int]], list[int]]


def shift_number(number: int, delta: int) -> int:
    width = FIELD_MAX - FIELD_MIN + 1
    return ((number - FIELD_MIN + delta) % width) + FIELD_MIN


def format_ticket(numbers: tuple[int, ...] | list[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def as_ticket(values: list[int], fallback: tuple[int, ...]) -> tuple[int, ...]:
    out: list[int] = []
    for value in [*values, *fallback, *range(FIELD_MIN, FIELD_MAX + 1)]:
        number = int(value)
        if FIELD_MIN <= number <= FIELD_MAX and number not in out:
            out.append(number)
        if len(out) == TICKET_SIZE:
            return tuple(out)
    raise RuntimeError("unable to build a full ticket")


def load_actuals() -> dict[str, dict[str, Any]]:
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    actuals = {
        str(row["period"]): {
            "date": str(row.get("timestamp", ""))[:10],
            "numbers": [int(number) for number in row["numbers"]],
            "source": "data/raw/keno8_history.json",
        }
        for row in rows
    }
    actuals.update(EXTERNAL_SETTLED_OVERRIDES)
    return actuals


def load_reports(actuals: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for path in sorted(ARCHIVE_DIR.glob("*/daily_prediction_report.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        period = str((payload.get("target") or {}).get("period") or path.parent.name)
        if period not in actuals:
            continue
        sources = extract_sources(period, payload)
        if sources:
            reports.append({"period": period, "payload": payload, "sources": sources})
    return sorted(reports, key=lambda row: row["period"])


def extract_sources(period: str, payload: dict[str, Any]) -> list[SourceTicket]:
    rows: list[SourceTicket] = []
    for line in payload.get("three_lines") or []:
        ticket = tuple(int(number) for number in (line.get("pick5") or [])[:TICKET_SIZE])
        if len(ticket) != TICKET_SIZE:
            continue
        validation = line.get("validation") or {}
        rows.append(source_ticket(period, line.get("key", "line"), line.get("label", ""), ticket, validation))
    for line in payload.get("experiment_lines") or []:
        ticket = tuple(int(number) for number in ((line.get("ticket") or {}).get("pick5") or [])[:TICKET_SIZE])
        if len(ticket) != TICKET_SIZE:
            continue
        metric = line.get("pool12_metric") or {}
        rows.append(source_ticket(period, line.get("source", "experiment"), line.get("source_note", ""), ticket, metric))
    ranked = sorted(rows, key=lambda row: (-row.declared_avg, -row.declared_ge5, row.source))
    return [
        SourceTicket(row.period, row.source, row.label, row.numbers, row.declared_avg, row.declared_ge5, index)
        for index, row in enumerate(ranked, start=1)
    ]


def source_ticket(period: str, source: str, label: str, ticket: tuple[int, ...], metric: dict[str, Any]) -> SourceTicket:
    return SourceTicket(
        period=period,
        source=str(source),
        label=str(label or source),
        numbers=ticket,
        declared_avg=float(metric.get("avg") or 0.0),
        declared_ge5=int(metric.get("ge5") or 0),
        rank=0,
    )


def variant_defs() -> list[tuple[str, str, VariantFn]]:
    return [
        ("base", "原票", lambda nums, prev: list(nums)),
        ("minus1", "整体-1", lambda nums, prev: [shift_number(number, -1) for number in nums]),
        ("plus1", "整体+1", lambda nums, prev: [shift_number(number, 1) for number in nums]),
        ("minus2", "整体-2", lambda nums, prev: [shift_number(number, -2) for number in nums]),
        ("plus2", "整体+2", lambda nums, prev: [shift_number(number, 2) for number in nums]),
        ("low_minus_high_plus", "低区-1高区+1", low_minus_high_plus),
        ("low_plus_high_minus", "低区+1高区-1", low_plus_high_minus),
        ("odd_minus_even_plus", "奇-1偶+1", odd_minus_even_plus),
        ("odd_plus_even_minus", "奇+1偶-1", odd_plus_even_minus),
        ("prev_touch_pull", "向上期开奖邻位牵引", prev_touch_pull),
        ("prev_gap_push", "避开上期邻位推开", prev_gap_push),
        ("tail_minus10", "同尾-10", lambda nums, prev: [shift_number(number, -10) for number in nums]),
        ("tail_plus10", "同尾+10", lambda nums, prev: [shift_number(number, 10) for number in nums]),
    ]


def low_minus_high_plus(numbers: tuple[int, ...], previous: set[int]) -> list[int]:
    return [shift_number(number, -1 if number <= LOW_CUTOFF else 1) for number in numbers]


def low_plus_high_minus(numbers: tuple[int, ...], previous: set[int]) -> list[int]:
    return [shift_number(number, 1 if number <= LOW_CUTOFF else -1) for number in numbers]


def odd_minus_even_plus(numbers: tuple[int, ...], previous: set[int]) -> list[int]:
    return [shift_number(number, -1 if number % 2 else 1) for number in numbers]


def odd_plus_even_minus(numbers: tuple[int, ...], previous: set[int]) -> list[int]:
    return [shift_number(number, 1 if number % 2 else -1) for number in numbers]


def prev_touch_pull(numbers: tuple[int, ...], previous: set[int]) -> list[int]:
    out: list[int] = []
    for number in numbers:
        if shift_number(number, -1) in previous:
            out.append(shift_number(number, -1))
        elif shift_number(number, 1) in previous:
            out.append(shift_number(number, 1))
        else:
            out.append(number)
    return out


def prev_gap_push(numbers: tuple[int, ...], previous: set[int]) -> list[int]:
    out: list[int] = []
    for number in numbers:
        if shift_number(number, -1) in previous:
            out.append(shift_number(number, 1))
        elif shift_number(number, 1) in previous:
            out.append(shift_number(number, -1))
        else:
            out.append(number)
    return out


def build_variants(source: SourceTicket, previous_actual: set[int]) -> list[VariantTicket]:
    rows: list[VariantTicket] = []
    prev_overlap = len(set(source.numbers) & previous_actual)
    prev_neighbor1 = sum(
        shift_number(number, -1) in previous_actual or shift_number(number, 1) in previous_actual
        for number in source.numbers
    )
    low_count = sum(number <= LOW_CUTOFF for number in source.numbers)
    for name, label, transform in variant_defs():
        ticket = as_ticket(transform(source.numbers, previous_actual), source.numbers)
        rows.append(
            VariantTicket(
                source.period,
                source.source,
                source.label,
                name,
                label,
                ticket,
                source.declared_avg,
                source.declared_ge5,
                source.rank,
                prev_overlap,
                prev_neighbor1,
                low_count,
            )
        )
    return rows


def hit_count(ticket: tuple[int, ...], actual: set[int]) -> int:
    return len(set(ticket) & actual)


def evaluate_strategy(
    name: str,
    reports: list[dict[str, Any]],
    actuals: dict[str, dict[str, Any]],
    selector: Callable[[str, list[VariantTicket], list[dict[str, Any]]], list[VariantTicket]],
) -> dict[str, Any]:
    history: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for report in reports:
        period = report["period"]
        variants = period_variants(report, actuals)
        chosen = selector(period, variants, history)
        actual = set(actuals[period]["numbers"])
        row = strategy_row(period, chosen, actual)
        rows.append(row)
        history.append({"period": period, "variants": variants, "actual": actual})
    return {"name": name, "summary": summarize_strategy(rows), "rows": rows}


def period_variants(report: dict[str, Any], actuals: dict[str, dict[str, Any]]) -> list[VariantTicket]:
    previous = previous_actual_for(report["period"], actuals)
    variants: list[VariantTicket] = []
    for source in report["sources"]:
        variants.extend(build_variants(source, previous))
    return variants


def previous_actual_for(period: str, actuals: dict[str, dict[str, Any]]) -> set[int]:
    previous_periods = [key for key in actuals if key < period]
    if not previous_periods:
        return set()
    return set(actuals[max(previous_periods)]["numbers"])


def strategy_row(period: str, chosen: list[VariantTicket], actual: set[int]) -> dict[str, Any]:
    tickets = []
    for item in chosen:
        hits = hit_count(item.numbers, actual)
        tickets.append({**variant_payload(item), "hits": hits})
    return {
        "period": period,
        "tickets": tickets,
        "max_hits": max([ticket["hits"] for ticket in tickets], default=0),
        "sum_hits": sum(ticket["hits"] for ticket in tickets),
    }


def variant_payload(item: VariantTicket) -> dict[str, Any]:
    return {
        "source": item.source,
        "label": item.label,
        "variant": item.variant,
        "variant_label": item.variant_label,
        "ticket": list(item.numbers),
        "copy_text": format_ticket(item.numbers),
        "declared_avg": item.declared_avg,
        "declared_ge5": item.declared_ge5,
        "source_rank": item.source_rank,
        "prev_overlap": item.prev_overlap,
        "prev_neighbor1": item.prev_neighbor1,
        "low_count": item.low_count,
    }


def summarize_strategy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    max_hits = [row["max_hits"] for row in rows]
    return {
        "periods": len(rows),
        "avg_max_hits": round(statistics.mean(max_hits), 4) if max_hits else 0.0,
        "ge2": sum(value >= 2 for value in max_hits),
        "ge3": sum(value >= 3 for value in max_hits),
        "ge4": sum(value >= 4 for value in max_hits),
        "ge5": sum(value >= 5 for value in max_hits),
        "exact": {str(key): max_hits.count(key) for key in range(TICKET_SIZE + 1)},
    }


def choose_declared_base(period: str, variants: list[VariantTicket], history: list[dict[str, Any]]) -> list[VariantTicket]:
    return top_unique([item for item in variants if item.variant == "base"], lambda item: declared_score(item))


def choose_declared_shift_family(period: str, variants: list[VariantTicket], history: list[dict[str, Any]]) -> list[VariantTicket]:
    wanted_sources = {item.source for item in choose_declared_base(period, variants, history)}
    candidates = [item for item in variants if item.source in wanted_sources and item.variant in {"base", "minus1", "plus1"}]
    return top_unique(candidates, lambda item: declared_score(item) + rolling_variant_bonus(item, history))


def choose_declared_prev_touch_ge2(period: str, variants: list[VariantTicket], history: list[dict[str, Any]]) -> list[VariantTicket]:
    top_sources = {item.source for item in choose_declared_base(period, variants, history)}
    candidates = []
    for item in variants:
        if item.source not in top_sources:
            continue
        wanted = "prev_touch_pull" if item.prev_overlap >= 2 else "base"
        if item.variant == wanted:
            candidates.append(item)
    return top_unique(candidates, declared_score)


def choose_declared_minus1(period: str, variants: list[VariantTicket], history: list[dict[str, Any]]) -> list[VariantTicket]:
    return top_unique([item for item in variants if item.variant == "minus1"], lambda item: declared_score(item))


def choose_latest_forensic_human(period: str, variants: list[VariantTicket], history: list[dict[str, Any]]) -> list[VariantTicket]:
    by_source = variants_by_source(variants)
    ranked_sources = sorted(by_source, key=lambda source: (-by_source[source][0].declared_avg, by_source[source][0].source_rank))
    first_source = ranked_sources[0]
    second_source = "fusion" if "fusion" in by_source and first_source != "fusion" else ranked_sources[1]
    return [
        pick_variant(by_source[first_source], "prev_touch_pull"),
        pick_variant(by_source[second_source], "minus1"),
    ]


def choose_rolling_variant(period: str, variants: list[VariantTicket], history: list[dict[str, Any]]) -> list[VariantTicket]:
    return top_unique(variants, lambda item: rolling_key_score(item, history, (item.source, item.variant)))


def choose_global_variant(period: str, variants: list[VariantTicket], history: list[dict[str, Any]]) -> list[VariantTicket]:
    return top_unique(variants, lambda item: declared_score(item) + rolling_key_score(item, history, (item.variant,)))


def declared_score(item: VariantTicket) -> float:
    return item.declared_avg * 10.0 + item.declared_ge5 * 0.2 - item.source_rank * 0.01


def variants_by_source(variants: list[VariantTicket]) -> dict[str, list[VariantTicket]]:
    rows: dict[str, list[VariantTicket]] = defaultdict(list)
    for item in variants:
        rows[item.source].append(item)
    return rows


def pick_variant(variants: list[VariantTicket], name: str) -> VariantTicket:
    for item in variants:
        if item.variant == name:
            return item
    raise RuntimeError(f"variant not found: {name}")


def rolling_variant_bonus(item: VariantTicket, history: list[dict[str, Any]]) -> float:
    return rolling_key_score(item, history, (item.source, item.variant)) * 2.0


def rolling_key_score(item: VariantTicket, history: list[dict[str, Any]], key: tuple[str, ...]) -> float:
    values = historical_hits(history, key)
    if len(values) < MIN_HISTORY_PERIODS:
        return item.declared_avg / 2.0
    return statistics.mean(values)


def historical_hits(history: list[dict[str, Any]], key: tuple[str, ...]) -> list[int]:
    out: list[int] = []
    for row in history:
        for item in row["variants"]:
            item_key = variant_key(item, key)
            if item_key == key:
                out.append(hit_count(item.numbers, row["actual"]))
    return out


def variant_key(item: VariantTicket, key: tuple[str, ...]) -> tuple[str, ...]:
    if len(key) == 1:
        return (item.variant,)
    return (item.source, item.variant)


def top_unique(candidates: list[VariantTicket], score_fn: Callable[[VariantTicket], float]) -> list[VariantTicket]:
    chosen: list[VariantTicket] = []
    seen_sources: set[str] = set()
    seen_tickets: set[tuple[int, ...]] = set()
    ranked = sorted(candidates, key=lambda item: (-score_fn(item), item.source_rank, item.source, item.variant))
    for item in ranked:
        if item.source in seen_sources or item.numbers in seen_tickets:
            continue
        chosen.append(item)
        seen_sources.add(item.source)
        seen_tickets.add(item.numbers)
        if len(chosen) == TOP_TICKETS:
            return chosen
    return chosen


def build_overfit_selector(reports: list[dict[str, Any]], actuals: dict[str, dict[str, Any]]) -> Callable:
    history = [{"period": row["period"], "variants": period_variants(row, actuals), "actual": set(actuals[row["period"]]["numbers"])} for row in reports]

    def selector(period: str, variants: list[VariantTicket], unused: list[dict[str, Any]]) -> list[VariantTicket]:
        return top_unique(variants, lambda item: rolling_key_score(item, history, (item.source, item.variant)))

    return selector


def offset_audit(reports: list[dict[str, Any]], actuals: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for report in reports:
        actual = set(actuals[report["period"]]["numbers"])
        for item in period_variants(report, actuals):
            hits = hit_count(item.numbers, actual)
            grouped[(item.source, item.variant)].append(hits)
            if report["period"] == reports[-1]["period"]:
                rows.append({**variant_payload(item), "hits": hits})
    summary = [
        {"source": source, "variant": variant, "avg_hits": round(statistics.mean(values), 4), "ge3": sum(v >= 3 for v in values), "ge4": sum(v >= 4 for v in values)}
        for (source, variant), values in grouped.items()
    ]
    return {"summary": sorted(summary, key=lambda row: (-row["avg_hits"], -row["ge4"], row["source"], row["variant"])), "latest_rows": rows}


def main() -> int:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    actuals = load_actuals()
    reports = load_reports(actuals)
    strategies = [
        evaluate_strategy("declared_avg_base_top2", reports, actuals, choose_declared_base),
        evaluate_strategy("declared_avg_shift_family_top2", reports, actuals, choose_declared_shift_family),
        evaluate_strategy("declared_avg_prev_touch_ge2_top2", reports, actuals, choose_declared_prev_touch_ge2),
        evaluate_strategy("declared_avg_minus1_top2", reports, actuals, choose_declared_minus1),
        evaluate_strategy("latest_forensic_avg_touch_plus_fusion_minus1", reports, actuals, choose_latest_forensic_human),
        evaluate_strategy("rolling_source_variant_top2", reports, actuals, choose_rolling_variant),
        evaluate_strategy("rolling_global_variant_top2", reports, actuals, choose_global_variant),
        evaluate_strategy("overfit_source_variant_top2", reports, actuals, build_overfit_selector(reports, actuals)),
    ]
    payload = build_payload(reports, actuals, strategies)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


def build_payload(reports: list[dict[str, Any]], actuals: dict[str, dict[str, Any]], strategies: list[dict[str, Any]]) -> dict[str, Any]:
    periods = [row["period"] for row in reports]
    latest_period = periods[-1] if periods else ""
    return {
        "stage": "stage155_offset_avg_dual_main",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {"periods": periods, "count": len(periods), "latest_period": latest_period},
        "external_settled_overrides": EXTERNAL_SETTLED_OVERRIDES,
        "actual_latest": actuals.get(latest_period, {}),
        "offset_audit": offset_audit(reports, actuals),
        "strategies": sorted(strategies, key=lambda row: (-row["summary"]["avg_max_hits"], -row["summary"]["ge4"], row["name"])),
    }


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage155 Offset Avg Dual Main",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- scope: {payload['scope']['count']} periods, latest={payload['scope']['latest_period']}",
        f"- latest actual: {format_ticket(payload['actual_latest'].get('numbers', []))}",
        "",
        "## Strategy Ranking",
        "",
        "| strategy | avg max | ge3 | ge4 | ge5 | latest tickets |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for strategy in payload["strategies"]:
        latest = strategy["rows"][-1] if strategy["rows"] else {}
        tickets = " / ".join(f"{row['copy_text']}({row['hits']})" for row in latest.get("tickets", []))
        summary = strategy["summary"]
        lines.append(f"| {strategy['name']} | {summary['avg_max_hits']:.4f} | {summary['ge3']} | {summary['ge4']} | {summary['ge5']} | {tickets} |")
    lines.extend(["", "## Recent Replay", "", "| period | base | minus1 | prev_touch_ge2 | forensic_touch_fusion_minus1 |", "|---|---:|---:|---:|---:|"])
    strategy_map = {row["name"]: row for row in payload["strategies"]}
    recent_periods = payload["scope"]["periods"][-RECENT_LIMIT:]
    for period in recent_periods:
        lines.append(
            "| "
            + " | ".join(
                [
                    period,
                    recent_max(strategy_map, "declared_avg_base_top2", period),
                    recent_max(strategy_map, "declared_avg_minus1_top2", period),
                    recent_max(strategy_map, "declared_avg_prev_touch_ge2_top2", period),
                    recent_max(strategy_map, "latest_forensic_avg_touch_plus_fusion_minus1", period),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Latest Offset Audit", "", "| source | variant | ticket | hits |", "|---|---|---|---:|"])
    for row in sorted(payload["offset_audit"]["latest_rows"], key=lambda item: (-item["hits"], -item["declared_avg"], item["source"], item["variant"]))[:24]:
        lines.append(f"| {row['source']} | {row['variant_label']} | {row['copy_text']} | {row['hits']} |")
    return "\n".join(lines) + "\n"


def recent_max(strategy_map: dict[str, dict[str, Any]], strategy: str, period: str) -> str:
    for row in strategy_map[strategy]["rows"]:
        if row["period"] == period:
            return str(row["max_hits"])
    return ""


if __name__ == "__main__":
    raise SystemExit(main())
