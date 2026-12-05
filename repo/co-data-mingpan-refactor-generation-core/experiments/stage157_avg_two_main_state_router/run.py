#!/usr/bin/env python3
"""Stage157: state router for avg-ranked two main tickets."""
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
STAGE156_REPORT = ROOT / "experiments" / "stage156_conditional_offset_rule_search" / "conditional_offset_rule_search.json"
STAGE_DIR = ROOT / "experiments" / "stage157_avg_two_main_state_router"
REPORT_PATH = STAGE_DIR / "avg_two_main_state_router.json"
SUMMARY_PATH = STAGE_DIR / "summary.md"

WARMUP_PERIODS = 8
MIN_BUCKET_SUPPORT = 4
TOP_RECENT = 8
TICKET_SIZE = 5


@dataclass(frozen=True)
class PeriodCase:
    period: str
    variants: list[Any]
    actual: set[int]
    features: dict[str, Any]


@dataclass(frozen=True)
class Policy:
    name: str
    label: str
    picker: Callable[[list[Any]], list[Any]]


def load_stage155_module() -> Any:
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
    cases = []
    for report in reports:
        variants = stage155.period_variants(report, actuals)
        cases.append(
            PeriodCase(
                period=report["period"],
                variants=variants,
                actual=set(actuals[report["period"]]["numbers"]),
                features=state_features(variants),
            )
        )
    return cases


def state_features(variants: list[Any]) -> dict[str, Any]:
    sources = base_by_source(variants)
    ranked = ranked_bases(variants)
    top1 = ranked[0]
    top2 = ranked[1] if len(ranked) > 1 else ranked[0]
    fusion = sources.get("fusion", top2)
    residual = sources.get("residual_attention", top2)
    data = sources.get("data", top2)
    return {
        "top1_source": top1.source,
        "top2_source": top2.source,
        "top1_prev_overlap": top1.prev_overlap,
        "top2_prev_overlap": top2.prev_overlap,
        "top1_prev_neighbor1": top1.prev_neighbor1,
        "top2_prev_neighbor1": top2.prev_neighbor1,
        "fusion_prev_overlap": fusion.prev_overlap,
        "fusion_prev_neighbor1": fusion.prev_neighbor1,
        "data_prev_neighbor1": data.prev_neighbor1,
        "residual_prev_overlap": residual.prev_overlap,
        "residual_prev_neighbor1": residual.prev_neighbor1,
        "avg_gap_1_2": round(float(top1.declared_avg) - float(top2.declared_avg), 4),
        "hot_shift_state": int(fusion.prev_overlap >= 3 or fusion.prev_neighbor1 >= 3),
        "residual_hot": int(residual.prev_overlap >= 3 or residual.prev_neighbor1 >= 3),
    }


def base_by_source(variants: list[Any]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for item in variants:
        if item.variant == "base":
            rows[item.source] = item
    return rows


def ranked_bases(variants: list[Any]) -> list[Any]:
    return sorted(base_by_source(variants).values(), key=lambda item: (-item.declared_avg, item.source_rank, item.source))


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
    return [item.source for item in ranked_bases(variants)]


def top_distinct(variants: list[Any], variant: str) -> list[Any]:
    sources = top_sources(variants)[:2]
    return [pick(variants, source, variant) for source in sources]


def top_touch_if_hot(variants: list[Any]) -> list[Any]:
    out = []
    for source in top_sources(variants)[:2]:
        base = pick(variants, source, "base")
        out.append(pick(variants, source, "prev_touch_pull" if base.prev_overlap >= 2 else "base"))
    return out


def residual_gap_plus(source: str, variant: str) -> Callable[[list[Any]], list[Any]]:
    def picker(variants: list[Any]) -> list[Any]:
        return [pick(variants, "residual_attention", "prev_gap_push"), pick(variants, source, variant)]

    return picker


def residual_gap_plus_fusion_hot(variants: list[Any]) -> list[Any]:
    fusion_base = pick(variants, "fusion", "base")
    variant = "minus1" if fusion_base.prev_overlap >= 3 or fusion_base.prev_neighbor1 >= 3 else "tail_minus10"
    return [pick(variants, "residual_attention", "prev_gap_push"), pick(variants, "fusion", variant)]


def human_touch_plus_fusion_minus1(variants: list[Any]) -> list[Any]:
    first_source = top_sources(variants)[0]
    return [pick(variants, first_source, "prev_touch_pull"), pick(variants, "fusion", "minus1")]


def policies() -> list[Policy]:
    return [
        Policy("avg_base", "avg前二原票", lambda variants: top_distinct(variants, "base")),
        Policy("avg_minus1", "avg前二整体-1", lambda variants: top_distinct(variants, "minus1")),
        Policy("avg_touch_if_hot", "avg前二热态邻位牵引", top_touch_if_hot),
        Policy("residual_gap_data_state", "residual避邻 + data状态", residual_gap_plus("data", "base")),
        Policy("residual_gap_fusion_minus1", "residual避邻 + fusion整体-1", residual_gap_plus("fusion", "minus1")),
        Policy("residual_gap_fusion_hot", "residual避邻 + fusion热态-1否则同尾10", residual_gap_plus_fusion_hot),
        Policy("human_touch_fusion_minus1", "avg第一邻位牵引 + fusion整体-1", human_touch_plus_fusion_minus1),
    ]


def ticket_hits(ticket: Any, actual: set[int]) -> int:
    return len(set(ticket.numbers) & actual)


def eval_policy(policy: Policy, cases: list[PeriodCase]) -> dict[str, Any]:
    rows = []
    for case in cases:
        tickets = policy.picker(case.variants)
        ticket_rows = ticket_rows_payload(tickets, case.actual)
        rows.append({"period": case.period, "features": case.features, "tickets": ticket_rows, "max_hits": max_hit(ticket_rows)})
    return {"name": policy.name, "label": policy.label, "summary": summarize(rows), "rows": rows}


def ticket_rows_payload(tickets: list[Any], actual: set[int]) -> list[dict[str, Any]]:
    return [
        {
            "source": item.source,
            "variant": item.variant,
            "variant_label": item.variant_label,
            "copy_text": fmt(item.numbers),
            "hits": ticket_hits(item, actual),
            "declared_avg": item.declared_avg,
            "prev_overlap": item.prev_overlap,
            "prev_neighbor1": item.prev_neighbor1,
        }
        for item in tickets
    ]


def max_hit(ticket_rows: list[dict[str, Any]]) -> int:
    return max([int(row["hits"]) for row in ticket_rows], default=0)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [int(row["max_hits"]) for row in rows]
    return {
        "periods": len(values),
        "avg_max_hits": round(statistics.mean(values), 4) if values else 0.0,
        "ge2": sum(value >= 2 for value in values),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "exact": {str(value): values.count(value) for value in range(TICKET_SIZE + 1)},
    }


def condition_keys(case: PeriodCase) -> dict[str, str]:
    f = case.features
    return {
        "fusion_hot": str(f["hot_shift_state"]),
        "residual_hot": str(f["residual_hot"]),
        "fusion_neighbor_ge3": str(int(f["fusion_prev_neighbor1"] >= 3)),
        "top1_overlap_ge2": str(int(f["top1_prev_overlap"] >= 2)),
        "top2_is_residual": str(int(f["top2_source"] == "residual_attention")),
        "avg_gap_low": str(int(float(f["avg_gap_1_2"]) <= 0.25)),
    }


def train_router(policy_results: dict[str, dict[str, Any]], train_cases: list[PeriodCase]) -> dict[str, Any]:
    best = best_global(policy_results, train_cases)
    candidates = [best]
    for feature in condition_keys(train_cases[-1]):
        candidates.append(best_condition_rule(policy_results, train_cases, feature, best["policy"]))
    return sorted(candidates, key=router_rank)[0]


def best_global(policy_results: dict[str, dict[str, Any]], train_cases: list[PeriodCase]) -> dict[str, Any]:
    rows = []
    periods = {case.period for case in train_cases}
    for name, result in policy_results.items():
        selected = [row for row in result["rows"] if row["period"] in periods]
        rows.append({"type": "global", "feature": "", "value": "", "policy": name, "summary": summarize(selected)})
    return sorted(rows, key=router_rank)[0]


def best_condition_rule(
    policy_results: dict[str, dict[str, Any]],
    train_cases: list[PeriodCase],
    feature: str,
    fallback_policy: str,
) -> dict[str, Any]:
    latest_value = condition_keys(train_cases[-1])[feature]
    matched_periods = {case.period for case in train_cases if condition_keys(case)[feature] == latest_value}
    if len(matched_periods) < MIN_BUCKET_SUPPORT:
        return {"type": "condition", "feature": feature, "value": latest_value, "policy": fallback_policy, "summary": {"periods": 0, "avg_max_hits": 0, "ge3": 0, "ge4": 0, "ge5": 0}}
    candidates = []
    for name, result in policy_results.items():
        selected = [row for row in result["rows"] if row["period"] in matched_periods]
        candidates.append({"type": "condition", "feature": feature, "value": latest_value, "policy": name, "summary": summarize(selected)})
    return sorted(candidates, key=router_rank)[0]


def router_rank(row: dict[str, Any]) -> tuple[float, float, float, str]:
    summary = row["summary"]
    score = summary.get("avg_max_hits", 0) * 8.0 + summary.get("ge4", 0) * 2.5 + summary.get("ge3", 0) * 0.5
    return (-score, -summary.get("avg_max_hits", 0), -summary.get("periods", 0), row["policy"])


def walk_router(policy_list: list[Policy], policy_results: dict[str, dict[str, Any]], cases: list[PeriodCase]) -> dict[str, Any]:
    policy_map = {policy.name: policy for policy in policy_list}
    rows = []
    for index in range(WARMUP_PERIODS, len(cases)):
        train = cases[:index]
        target = cases[index]
        rule = train_router(policy_results, train)
        policy = policy_map[rule["policy"]]
        tickets = ticket_rows_payload(policy.picker(target.variants), target.actual)
        rows.append(
            {
                "period": target.period,
                "router_rule": rule,
                "policy": policy.name,
                "features": target.features,
                "tickets": tickets,
                "max_hits": max_hit(tickets),
            }
        )
    return {"summary": summarize(rows), "choice_frequency": dict(Counter(row["policy"] for row in rows)), "rows": rows}


def fmt(numbers: Any) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def load_stage156_reference() -> dict[str, Any]:
    if not STAGE156_REPORT.exists():
        return {}
    payload = json.loads(STAGE156_REPORT.read_text(encoding="utf-8"))
    return {
        "walk_forward_modes": {key: value.get("summary") for key, value in payload.get("walk_forward_modes", {}).items()},
        "top_full_fit_cards": payload.get("top_full_fit_cards", [])[:5],
    }


def build_payload(cases: list[PeriodCase]) -> dict[str, Any]:
    policy_list = policies()
    policy_results = {policy.name: eval_policy(policy, cases) for policy in policy_list}
    router = walk_router(policy_list, policy_results, cases)
    latest_rows = latest_policy_rows(policy_list, cases[-1])
    return {
        "stage": "stage157_avg_two_main_state_router",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {"periods": [case.period for case in cases], "count": len(cases), "warmup": WARMUP_PERIODS},
        "stage156_reference": load_stage156_reference(),
        "policy_results": sorted(policy_results.values(), key=lambda row: rank_policy(row)),
        "walk_router": router,
        "latest_features": cases[-1].features,
        "latest_policy_rows": latest_rows,
    }


def rank_policy(row: dict[str, Any]) -> tuple[float, float, str]:
    summary = row["summary"]
    score = summary["avg_max_hits"] * 10.0 + summary["ge4"] * 1.5 + summary["ge3"] * 0.25
    return (-score, -summary["avg_max_hits"], row["name"])


def latest_policy_rows(policy_list: list[Policy], latest: PeriodCase) -> list[dict[str, Any]]:
    rows = []
    for policy in policy_list:
        tickets = ticket_rows_payload(policy.picker(latest.variants), latest.actual)
        rows.append({"policy": policy.name, "label": policy.label, "tickets": tickets, "max_hits": max_hit(tickets)})
    return sorted(rows, key=lambda row: (-row["max_hits"], row["policy"]))


def render_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage157 Avg Two Main State Router",
        "",
        f"- generated_at: {payload['generated_at']}",
        f"- periods: {payload['scope']['count']} / warmup={payload['scope']['warmup']}",
        "",
        "## Policy Ranking",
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
    summary = payload["walk_router"]["summary"]
    lines.extend(
        [
            f"- avg_max_hits: {summary['avg_max_hits']:.4f}",
            f"- ge3/ge4/ge5: {summary['ge3']} / {summary['ge4']} / {summary['ge5']}",
            f"- choice_frequency: {payload['walk_router']['choice_frequency']}",
            "",
            "### Recent Router Rows",
            "",
            "| period | policy | rule | tickets | max |",
            "|---|---|---|---|---:|",
        ]
    )
    for row in payload["walk_router"]["rows"][-TOP_RECENT:]:
        rule = row["router_rule"]
        rule_text = rule["type"] if rule["type"] == "global" else f"{rule['feature']}={rule['value']}"
        tickets = " / ".join(f"{ticket['copy_text']}({ticket['hits']})" for ticket in row["tickets"])
        lines.append(f"| {row['period']} | {row['policy']} | {rule_text} | {tickets} | {row['max_hits']} |")
    lines.extend(["", "## Latest State", "", "```json", json.dumps(payload["latest_features"], ensure_ascii=False, indent=2), "```"])
    return "\n".join(lines) + "\n"


def main() -> int:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    stage155 = load_stage155_module()
    cases = load_cases(stage155)
    payload = build_payload(cases)
    REPORT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_PATH.write_text(render_summary(payload), encoding="utf-8")
    print(json.dumps({"ok": True, "report": str(REPORT_PATH), "summary": str(SUMMARY_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
