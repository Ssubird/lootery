#!/usr/bin/env python3
"""Stage156: rolling search over conditional offset rules for two main tickets."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
STAGE155_RUN = ROOT / "experiments" / "stage155_offset_avg_dual_main" / "run.py"
STAGE155_REPORT = ROOT / "experiments" / "stage155_offset_avg_dual_main" / "offset_avg_dual_main.json"
STAGE_DIR = ROOT / "experiments" / "stage156_conditional_offset_rule_search"
REPORT_PATH = STAGE_DIR / "conditional_offset_rule_search.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

WARMUP_PERIODS = 8
TOP_CARD_LIMIT = 16
RECENT_LIMIT = 8
RECENT_TRAIN_WINDOW = 8
CARD_NAME_LIMIT = 70

SOURCE_SELECTORS = ("top1", "top2_distinct", "fusion", "residual_attention", "data")
SLOT1_SELECTORS = ("top1", "top2_distinct")
VARIANT_POLICIES = (
    "base",
    "minus1",
    "plus1",
    "prev_touch_pull",
    "prev_gap_push",
    "tail_minus10",
    "touch_if_overlap_ge2",
    "minus1_if_overlap_ge3",
    "minus1_if_neighbor_ge3",
    "minus1_if_hot_state",
    "tail10_else_minus1_hot",
)


@dataclass(frozen=True)
class RuleCard:
    first_selector: str
    first_policy: str
    second_selector: str
    second_policy: str
    score_mode: str

    @property
    def name(self) -> str:
        return "|".join(
            [self.first_selector, self.first_policy, self.second_selector, self.second_policy, self.score_mode]
        )


@dataclass(frozen=True)
class PeriodCase:
    period: str
    variants: list[Any]
    actual: set[int]


def load_stage155_module() -> Any:
    spec = importlib.util.spec_from_file_location("stage155_offset_avg_dual_main", STAGE155_RUN)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {STAGE155_RUN}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_cases(stage155: Any) -> list[PeriodCase]:
    actuals = stage155.load_actuals()
    reports = stage155.load_reports(actuals)
    return [
        PeriodCase(row["period"], stage155.period_variants(row, actuals), set(actuals[row["period"]]["numbers"]))
        for row in reports
    ]


def generate_cards() -> list[RuleCard]:
    cards: list[RuleCard] = []
    for first_selector in SLOT1_SELECTORS:
        for second_selector in SOURCE_SELECTORS:
            for first_policy in VARIANT_POLICIES:
                for second_policy in VARIANT_POLICIES:
                    for score_mode in ("declared", "state_weighted"):
                        cards.append(
                            RuleCard(first_selector, first_policy, second_selector, second_policy, score_mode)
                        )
    return cards


def by_source(variants: list[Any]) -> dict[str, list[Any]]:
    grouped: dict[str, list[Any]] = {}
    for item in variants:
        grouped.setdefault(item.source, []).append(item)
    return grouped


def ranked_sources(variants: list[Any]) -> list[str]:
    best: dict[str, Any] = {}
    for item in variants:
        if item.variant != "base":
            continue
        current = best.get(item.source)
        if current is None or source_rank_key(item) < source_rank_key(current):
            best[item.source] = item
    return [item.source for item in sorted(best.values(), key=source_rank_key)]


def source_rank_key(item: Any) -> tuple[float, int, str]:
    return (-float(item.declared_avg), int(item.source_rank), str(item.source))


def select_source(selector: str, variants: list[Any], used: set[str]) -> str | None:
    ranks = [source for source in ranked_sources(variants) if source not in used]
    grouped = by_source(variants)
    if selector == "top1":
        return ranks[0] if ranks else None
    if selector == "top2_distinct":
        return ranks[1] if len(ranks) > 1 else (ranks[0] if ranks else None)
    if selector in grouped and selector not in used:
        return selector
    return ranks[0] if ranks else None


def variant_for_policy(policy: str, variants: list[Any]) -> Any:
    base = pick_variant(variants, "base")
    if policy == "touch_if_overlap_ge2":
        return pick_variant(variants, "prev_touch_pull" if base.prev_overlap >= 2 else "base")
    if policy == "minus1_if_overlap_ge3":
        return pick_variant(variants, "minus1" if base.prev_overlap >= 3 else "base")
    if policy == "minus1_if_neighbor_ge3":
        return pick_variant(variants, "minus1" if base.prev_neighbor1 >= 3 else "base")
    if policy == "minus1_if_hot_state":
        hot_state = base.prev_overlap >= 3 or base.prev_neighbor1 >= 3
        return pick_variant(variants, "minus1" if hot_state else "base")
    if policy == "tail10_else_minus1_hot":
        hot_state = base.prev_overlap >= 3 or base.prev_neighbor1 >= 3
        return pick_variant(variants, "minus1" if hot_state else "tail_minus10")
    return pick_variant(variants, policy)


def pick_variant(variants: list[Any], name: str) -> Any:
    for item in variants:
        if item.variant == name:
            return item
    raise RuntimeError(f"missing variant {name}")


def apply_card(card: RuleCard, variants: list[Any]) -> list[Any]:
    grouped = by_source(variants)
    chosen: list[Any] = []
    used: set[str] = set()
    for selector, policy in [(card.first_selector, card.first_policy), (card.second_selector, card.second_policy)]:
        source = select_source(selector, variants, used)
        if source is None:
            continue
        chosen.append(variant_for_policy(policy, grouped[source]))
        used.add(source)
    return chosen


def hit_count(ticket: Any, actual: set[int]) -> int:
    return len(set(ticket.numbers) & actual)


def evaluate_card(card: RuleCard, cases: list[PeriodCase]) -> dict[str, Any]:
    rows = []
    for case in cases:
        tickets = apply_card(card, case.variants)
        hits = [hit_count(ticket, case.actual) for ticket in tickets]
        rows.append({"period": case.period, "max_hits": max(hits, default=0), "hits": hits})
    return {"card": asdict(card), "name": card.name, "summary": summarize_rows(rows), "rows": rows}


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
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


def rank_card_avg(result: dict[str, Any]) -> tuple[float, float, str]:
    summary = result["summary"]
    score = summary["avg_max_hits"] * 10.0 + summary["ge4"] * 1.5 + summary["ge3"] * 0.25
    return (-score, -summary["avg_max_hits"], result["name"])


def rank_card_ge4(result: dict[str, Any]) -> tuple[float, float, str]:
    summary = result["summary"]
    score = summary["ge4"] * 6.0 + summary["ge3"] * 1.2 + summary["avg_max_hits"] * 2.0
    return (-score, -summary["avg_max_hits"], result["name"])


Ranker = Callable[[dict[str, Any]], tuple[float, float, str]]


def walk_forward(
    cards: list[RuleCard],
    cases: list[PeriodCase],
    *,
    ranker: Ranker,
    train_window: int | None = None,
) -> dict[str, Any]:
    rows = []
    selected_names: list[str] = []
    for index in range(WARMUP_PERIODS, len(cases)):
        train = cases[:index]
        if train_window is not None:
            train = train[-train_window:]
        target = cases[index]
        best = sorted((evaluate_card(card, train) for card in cards), key=ranker)[0]
        card = RuleCard(**best["card"])
        tickets = apply_card(card, target.variants)
        ticket_rows = ticket_payloads(tickets, target.actual)
        selected_names.append(card.name)
        rows.append(
            {
                "period": target.period,
                "selected_card": best["name"],
                "train_summary": best["summary"],
                "tickets": ticket_rows,
                "max_hits": max([row["hits"] for row in ticket_rows], default=0),
            }
        )
    return {
        "summary": summarize_rows(rows),
        "choice_frequency": dict(Counter(selected_names).most_common()),
        "rows": rows,
    }


def ticket_payloads(tickets: list[Any], actual: set[int]) -> list[dict[str, Any]]:
    return [
        {
            "source": ticket.source,
            "variant": ticket.variant,
            "variant_label": ticket.variant_label,
            "copy_text": format_ticket(ticket.numbers),
            "hits": hit_count(ticket, actual),
            "prev_overlap": ticket.prev_overlap,
            "prev_neighbor1": ticket.prev_neighbor1,
            "declared_avg": ticket.declared_avg,
        }
        for ticket in tickets
    ]


def format_ticket(numbers: Any) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def latest_full_fit(top_cards: list[dict[str, Any]], cases: list[PeriodCase]) -> list[dict[str, Any]]:
    latest = cases[-1]
    rows = []
    for result in top_cards:
        card = RuleCard(**result["card"])
        rows.append(
            {
                "name": result["name"],
                "summary": result["summary"],
                "tickets": ticket_payloads(apply_card(card, latest.variants), latest.actual),
            }
        )
    return rows


def load_stage155_summary() -> dict[str, Any]:
    if not STAGE155_REPORT.exists():
        return {}
    payload = json.loads(STAGE155_REPORT.read_text(encoding="utf-8"))
    return {
        "scope": payload.get("scope"),
        "strategies": [
            {"name": row.get("name"), "summary": row.get("summary"), "latest": (row.get("rows") or [{}])[-1]}
            for row in payload.get("strategies", [])
        ],
    }


def build_payload(stage155: Any, cases: list[PeriodCase], cards: list[RuleCard]) -> dict[str, Any]:
    all_results_avg = sorted((evaluate_card(card, cases) for card in cards), key=rank_card_avg)
    all_results_ge4 = sorted((evaluate_card(card, cases) for card in cards), key=rank_card_ge4)
    top_cards = merge_top_cards(all_results_avg, all_results_ge4)
    return {
        "stage": "stage156_conditional_offset_rule_search",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {"periods": [case.period for case in cases], "count": len(cases), "warmup": WARMUP_PERIODS},
        "stage155_reference": load_stage155_summary(),
        "walk_forward": walk_forward(cards, cases, ranker=rank_card_avg),
        "walk_forward_modes": {
            "avg_tilted": walk_forward(cards, cases, ranker=rank_card_avg),
            "ge4_tilted": walk_forward(cards, cases, ranker=rank_card_ge4),
            "recent8_ge4_tilted": walk_forward(cards, cases, ranker=rank_card_ge4, train_window=RECENT_TRAIN_WINDOW),
        },
        "top_full_fit_cards": top_cards,
        "top_ge4_cards": all_results_ge4[:TOP_CARD_LIMIT],
        "latest_full_fit": latest_full_fit(top_cards[:TOP_CARD_LIMIT], cases),
        "latest_actual": sorted(cases[-1].actual),
    }


def merge_top_cards(*ranked_lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ranked in ranked_lists:
        for row in ranked:
            if row["name"] in seen:
                continue
            rows.append(row)
            seen.add(row["name"])
            if len(rows) >= TOP_CARD_LIMIT:
                return rows
    return rows


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage156 Conditional Offset Rule Search",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- periods: {payload['scope']['count']} / warmup={payload['scope']['warmup']}",
        f"- latest actual: {format_ticket(payload['latest_actual'])}",
        "",
        "## Walk Forward",
        "",
    ]
    wf = payload["walk_forward"]
    lines.extend(["| mode | avg | ge3 | ge4 | ge5 |", "|---|---:|---:|---:|---:|"])
    for mode, result in payload["walk_forward_modes"].items():
        summary = result["summary"]
        lines.append(
            f"| {mode} | {summary['avg_max_hits']:.4f} | {summary['ge3']} | {summary['ge4']} | {summary['ge5']} |"
        )
    lines.extend(["", "### Recent Walk Rows: avg_tilted", "", "| period | card | tickets | max |", "|---|---|---|---:|"])
    for row in wf["rows"][-RECENT_LIMIT:]:
        card = short_name(row["selected_card"])
        tickets = " / ".join(f"{ticket['copy_text']}({ticket['hits']})" for ticket in row["tickets"])
        lines.append(f"| {row['period']} | {card} | {tickets} | {row['max_hits']} |")
    lines.extend(["", "## Top Full-Fit Cards", "", "| card | avg | ge3 | ge4 | latest tickets |", "|---|---:|---:|---:|---|"])
    latest_by_name = {row["name"]: row for row in payload["latest_full_fit"]}
    for row in payload["top_full_fit_cards"][:8]:
        summary = row["summary"]
        latest = latest_by_name.get(row["name"], {})
        tickets = " / ".join(f"{ticket['copy_text']}({ticket['hits']})" for ticket in latest.get("tickets", []))
        lines.append(f"| {short_name(row['name'])} | {summary['avg_max_hits']:.4f} | {summary['ge3']} | {summary['ge4']} | {tickets} |")
    return "\n".join(lines) + "\n"


def summary_bullets(summary: dict[str, Any]) -> list[str]:
    return [
        f"- avg_max_hits: {summary['avg_max_hits']:.4f}",
        f"- ge3/ge4/ge5: {summary['ge3']} / {summary['ge4']} / {summary['ge5']}",
        f"- exact: {summary['exact']}",
    ]


def short_name(name: str) -> str:
    return name if len(name) <= CARD_NAME_LIMIT else name[: CARD_NAME_LIMIT - 3] + "..."


def main() -> int:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    stage155 = load_stage155_module()
    cases = build_cases(stage155)
    cards = generate_cards()
    payload = build_payload(stage155, cases, cards)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
