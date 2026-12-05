#!/usr/bin/env python3
"""Stage159: use previous-period near-miss errors to route the next two tickets."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
STAGE155_RUN = ROOT / "experiments" / "stage155_offset_avg_dual_main" / "run.py"
STAGE_DIR = ROOT / "experiments" / "stage159_previous_error_memory_router"
REPORT_PATH = STAGE_DIR / "previous_error_memory_router.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

WARMUP_PERIODS = 8
MIN_SUPPORT = 4
RECENT_LIMIT = 8
FIELD_MIN = 1
FIELD_MAX = 80


@dataclass(frozen=True)
class PeriodCase:
    period: str
    variants: list[Any]
    actual: set[int]
    prev_error: dict[str, Any]


@dataclass(frozen=True)
class Policy:
    name: str
    label: str
    picker: Callable[[list[Any]], list[Any]]


@dataclass(frozen=True)
class ConditionKey:
    feature: str
    value: str


def load_stage155() -> Any:
    spec = importlib.util.spec_from_file_location("stage155_offset_avg_dual_main", STAGE155_RUN)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {STAGE155_RUN}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def shift_number(number: int, delta: int) -> int:
    return ((number - FIELD_MIN + delta) % (FIELD_MAX - FIELD_MIN + 1)) + FIELD_MIN


def fmt(numbers: Any) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def load_cases(stage155: Any) -> list[PeriodCase]:
    actuals = stage155.load_actuals()
    reports = stage155.load_reports(actuals)
    raw = []
    for report in reports:
        period = report["period"]
        raw.append(
            {
                "period": period,
                "variants": stage155.period_variants(report, actuals),
                "actual": set(actuals[period]["numbers"]),
            }
        )
    cases: list[PeriodCase] = []
    for index, row in enumerate(raw):
        prev_error = error_features(raw[index - 1]) if index > 0 else {}
        cases.append(PeriodCase(row["period"], row["variants"], row["actual"], prev_error))
    return cases


def base_variants(row: dict[str, Any]) -> list[Any]:
    return [item for item in row["variants"] if item.variant == "base"]


def error_features(row: dict[str, Any]) -> dict[str, Any]:
    source_rows = {item.source: source_error(item, row["actual"]) for item in base_variants(row)}
    best_shift = max(source_rows.items(), key=lambda item: item[1]["best_shift_hits"])
    best_soft = max(source_rows.items(), key=lambda item: item[1]["soft1_hits"])
    return {
        "period": row["period"],
        "sources": source_rows,
        "best_shift_source": best_shift[0],
        "best_shift_hits": best_shift[1]["best_shift_hits"],
        "best_soft_source": best_soft[0],
        "best_soft_hits": best_soft[1]["soft1_hits"],
        "fusion_shift_minus_ge3": int(source_rows.get("fusion", {}).get("shift_minus_hits", 0) >= 3),
        "fusion_soft_ge4": int(source_rows.get("fusion", {}).get("soft1_hits", 0) >= 4),
        "residual_soft_ge4": int(source_rows.get("residual_attention", {}).get("soft1_hits", 0) >= 4),
        "any_shift_ge4": int(best_shift[1]["best_shift_hits"] >= 4),
    }


def source_error(item: Any, actual: set[int]) -> dict[str, int]:
    exact = len(set(item.numbers) & actual)
    near1 = sum(
        number not in actual and (shift_number(number, -1) in actual or shift_number(number, 1) in actual)
        for number in item.numbers
    )
    shift_minus = len({shift_number(number, -1) for number in item.numbers} & actual)
    shift_plus = len({shift_number(number, 1) for number in item.numbers} & actual)
    return {
        "exact_hits": exact,
        "near1_only": near1,
        "soft1_hits": exact + near1,
        "shift_minus_hits": shift_minus,
        "shift_plus_hits": shift_plus,
        "best_shift_hits": max(shift_minus, shift_plus),
    }


def by_source(variants: list[Any]) -> dict[str, list[Any]]:
    rows: dict[str, list[Any]] = defaultdict(list)
    for item in variants:
        rows[item.source].append(item)
    return dict(rows)


def pick(variants: list[Any], source: str, variant: str) -> Any:
    for item in by_source(variants).get(source, []):
        if item.variant == variant:
            return item
    raise RuntimeError(f"missing {source}/{variant}")


def top_sources(variants: list[Any]) -> list[str]:
    bases = [item for item in variants if item.variant == "base"]
    ranked = sorted(bases, key=lambda item: (-item.declared_avg, item.source_rank, item.source))
    return [item.source for item in ranked]


def policy_list() -> list[Policy]:
    return [
        Policy("avg_base", "avg前二原票", lambda variants: [pick(variants, source, "base") for source in top_sources(variants)[:2]]),
        Policy("avg_minus1", "avg前二整体-1", lambda variants: [pick(variants, source, "minus1") for source in top_sources(variants)[:2]]),
        Policy("avg_touch", "avg前二邻位牵引", lambda variants: [pick(variants, source, "prev_touch_pull") for source in top_sources(variants)[:2]]),
        Policy("residual_gap_fusion_minus1", "residual避邻+fusion整体-1", lambda variants: [pick(variants, "residual_attention", "prev_gap_push"), pick(variants, "fusion", "minus1")]),
        Policy("residual_gap_fusion_tail10", "residual避邻+fusion同尾-10", lambda variants: [pick(variants, "residual_attention", "prev_gap_push"), pick(variants, "fusion", "tail_minus10")]),
        Policy("human_touch_fusion_minus1", "avg第一邻位牵引+fusion整体-1", lambda variants: [pick(variants, top_sources(variants)[0], "prev_touch_pull"), pick(variants, "fusion", "minus1")]),
    ]


def hit_count(ticket: Any, actual: set[int]) -> int:
    return len(set(ticket.numbers) & actual)


def ticket_payload(tickets: list[Any], actual: set[int]) -> list[dict[str, Any]]:
    return [
        {
            "source": item.source,
            "variant": item.variant,
            "copy_text": fmt(item.numbers),
            "hits": hit_count(item, actual),
            "prev_overlap": item.prev_overlap,
            "prev_neighbor1": item.prev_neighbor1,
        }
        for item in tickets
    ]


def max_hits(tickets: list[dict[str, Any]]) -> int:
    return max([ticket["hits"] for ticket in tickets], default=0)


def eval_policy(policy: Policy, cases: list[PeriodCase]) -> dict[str, Any]:
    rows = []
    for case in cases:
        tickets = ticket_payload(policy.picker(case.variants), case.actual)
        rows.append({"period": case.period, "prev_error": case.prev_error, "tickets": tickets, "max_hits": max_hits(tickets)})
    return {"name": policy.name, "label": policy.label, "summary": summarize(rows), "rows": rows}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [row["max_hits"] for row in rows]
    return {
        "periods": len(values),
        "avg_max_hits": round(statistics.mean(values), 4) if values else 0.0,
        "ge2": sum(value >= 2 for value in values),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "exact": {str(value): values.count(value) for value in range(6)},
    }


def condition_values(case: PeriodCase) -> dict[str, str]:
    prev = case.prev_error
    return {
        "prev_fusion_shift_minus_ge3": str(prev.get("fusion_shift_minus_ge3", 0)),
        "prev_fusion_soft_ge4": str(prev.get("fusion_soft_ge4", 0)),
        "prev_residual_soft_ge4": str(prev.get("residual_soft_ge4", 0)),
        "prev_any_shift_ge4": str(prev.get("any_shift_ge4", 0)),
        "prev_best_shift_source": str(prev.get("best_shift_source", "")),
        "prev_best_soft_source": str(prev.get("best_soft_source", "")),
    }


def rank_summary(summary: dict[str, Any]) -> float:
    return summary["avg_max_hits"] * 8.0 + summary["ge4"] * 2.0 + summary["ge3"] * 0.4


def train_choice(policy_results: dict[str, dict[str, Any]], train: list[PeriodCase], current: PeriodCase) -> dict[str, Any]:
    options = [global_choice(policy_results, train)]
    for feature, value in condition_values(current).items():
        options.append(condition_choice(policy_results, train, ConditionKey(feature, value)))
    return sorted(options, key=lambda row: (-row["score"], row["policy"]))[0]


def global_choice(policy_results: dict[str, dict[str, Any]], train: list[PeriodCase]) -> dict[str, Any]:
    periods = {case.period for case in train}
    choices = []
    for name, result in policy_results.items():
        rows = [row for row in result["rows"] if row["period"] in periods]
        summary = summarize(rows)
        choices.append({"type": "global", "feature": "", "value": "", "policy": name, "summary": summary, "score": rank_summary(summary)})
    return max(choices, key=lambda row: row["score"])


def condition_choice(policy_results: dict[str, dict[str, Any]], train: list[PeriodCase], key: ConditionKey) -> dict[str, Any]:
    periods = {case.period for case in train if condition_values(case).get(key.feature) == key.value}
    if len(periods) < MIN_SUPPORT:
        return {
            "type": "condition",
            "feature": key.feature,
            "value": key.value,
            "policy": "avg_base",
            "summary": {"periods": 0, "avg_max_hits": 0, "ge3": 0, "ge4": 0, "ge5": 0},
            "score": -1.0,
        }
    choices = []
    for name, result in policy_results.items():
        rows = [row for row in result["rows"] if row["period"] in periods]
        summary = summarize(rows)
        choices.append(
            {
                "type": "condition",
                "feature": key.feature,
                "value": key.value,
                "policy": name,
                "summary": summary,
                "score": rank_summary(summary),
            }
        )
    return max(choices, key=lambda row: row["score"])


def walk_router(policies: list[Policy], policy_results: dict[str, dict[str, Any]], cases: list[PeriodCase]) -> dict[str, Any]:
    by_name = {policy.name: policy for policy in policies}
    rows = []
    for index in range(max(1, WARMUP_PERIODS), len(cases)):
        train = cases[1:index]
        current = cases[index]
        choice = train_choice(policy_results, train, current)
        policy = by_name[choice["policy"]]
        tickets = ticket_payload(policy.picker(current.variants), current.actual)
        rows.append(
            {
                "period": current.period,
                "choice": choice,
                "prev_error": current.prev_error,
                "tickets": tickets,
                "max_hits": max_hits(tickets),
            }
        )
    return {"summary": summarize(rows), "choice_frequency": dict(Counter(row["choice"]["policy"] for row in rows)), "rows": rows}


def build_payload(cases: list[PeriodCase]) -> dict[str, Any]:
    policies = policy_list()
    policy_results = {policy.name: eval_policy(policy, cases[1:]) for policy in policies}
    router = walk_router(policies, policy_results, cases)
    return {
        "stage": "stage159_previous_error_memory_router",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {"periods": [case.period for case in cases], "count": len(cases), "warmup": WARMUP_PERIODS},
        "policy_results": sorted(policy_results.values(), key=lambda row: -rank_summary(row["summary"])),
        "walk_router": router,
        "latest_previous_error": cases[-1].prev_error,
        "latest_policy_rows": latest_policy_rows(policies, cases[-1]),
    }


def latest_policy_rows(policies: list[Policy], latest: PeriodCase) -> list[dict[str, Any]]:
    rows = []
    for policy in policies:
        tickets = ticket_payload(policy.picker(latest.variants), latest.actual)
        rows.append({"policy": policy.name, "label": policy.label, "tickets": tickets, "max_hits": max_hits(tickets)})
    return sorted(rows, key=lambda row: (-row["max_hits"], row["policy"]))


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage159 Previous Error Memory Router",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- periods: {payload['scope']['count']} / warmup={payload['scope']['warmup']}",
        "",
        "## Policy Ranking On Post-Error Periods",
        "",
        "| policy | avg | ge3 | ge4 | latest tickets |",
        "|---|---:|---:|---:|---|",
    ]
    latest = {row["policy"]: row for row in payload["latest_policy_rows"]}
    for row in payload["policy_results"]:
        summary = row["summary"]
        tickets = " / ".join(f"{ticket['copy_text']}({ticket['hits']})" for ticket in latest[row["name"]]["tickets"])
        lines.append(f"| {row['label']} | {summary['avg_max_hits']:.4f} | {summary['ge3']} | {summary['ge4']} | {tickets} |")
    lines.extend(["", "## Walk Router", ""])
    router_summary = payload["walk_router"]["summary"]
    lines.extend(
        [
            f"- avg_max_hits: {router_summary['avg_max_hits']:.4f}",
            f"- ge3/ge4/ge5: {router_summary['ge3']} / {router_summary['ge4']} / {router_summary['ge5']}",
            f"- choice_frequency: {payload['walk_router']['choice_frequency']}",
            "",
            "### Recent Rows",
            "",
            "| period | policy | condition | tickets | max |",
            "|---|---|---|---|---:|",
        ]
    )
    for row in payload["walk_router"]["rows"][-RECENT_LIMIT:]:
        choice = row["choice"]
        condition = "global" if choice["type"] == "global" else f"{choice['feature']}={choice['value']}"
        tickets = " / ".join(f"{ticket['copy_text']}({ticket['hits']})" for ticket in row["tickets"])
        lines.append(f"| {row['period']} | {choice['policy']} | {condition} | {tickets} | {row['max_hits']} |")
    lines.extend(["", "## Latest Previous Error", "", "```json", json.dumps(payload["latest_previous_error"], ensure_ascii=False, indent=2), "```"])
    return "\n".join(lines) + "\n"


def main() -> int:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    stage155 = load_stage155()
    cases = load_cases(stage155)
    payload = build_payload(cases)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
