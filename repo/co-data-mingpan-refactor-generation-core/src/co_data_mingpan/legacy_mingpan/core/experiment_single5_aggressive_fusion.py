#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-ticket fusion and aggressive jackpot routers for Keno8."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True


import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import experiment_route_fusion_optimizer as base


OUTPUT_DIR = base.OUTPUT_DIR
REPORT_JSON = OUTPUT_DIR / "keno8_single5_aggressive_fusion.json"
REPORT_MD = OUTPUT_DIR / "keno8_single5_aggressive_fusion.md"
MIN_FIXED_N = 150
PATTERNS5 = [
    (0, 1, 2, 3, 4),
    (0, 1, 2, 3, 5),
    (0, 1, 2, 3, 6),
    (0, 1, 2, 4, 5),
    (0, 1, 2, 4, 6),
    (0, 1, 3, 4, 5),
    (0, 2, 3, 4, 5),
    (1, 2, 3, 4, 5),
    (0, 1, 2, 7, 8),
    (0, 1, 2, 8, 9),
    (0, 1, 2, 9, 10),
    (0, 1, 2, 10, 11),
]


def unique(numbers: Iterable[Any]) -> List[int]:
    result: List[int] = []
    for value in numbers:
        number = int(value)
        if number not in result:
            result.append(number)
    return result


def add_ticket(tickets: Dict[str, List[int]], name: str, numbers: Iterable[Any]) -> None:
    ticket = unique(numbers)
    if len(ticket) != 5:
        raise ValueError(f"{name} is not a 5-number ticket: {ticket}")
    tickets[name] = ticket


def main_ticket(node: Mapping[str, Any]) -> List[int]:
    return unique(node["tickets"]["main"])


def cover_tickets(node: Mapping[str, Any]) -> List[List[int]]:
    dan = unique(node["dan"])
    tuo = unique(node["tuo"])
    need = 5 - len(dan)
    return [dan + list(combo) for combo in itertools.combinations(tuo, need)]


def add_cover(tickets: Dict[str, List[int]], prefix: str, node: Mapping[str, Any]) -> None:
    for index, ticket in enumerate(cover_tickets(node), start=1):
        add_ticket(tickets, f"{prefix}_t{index:03d}", ticket)


def add_pool_patterns(tickets: Dict[str, List[int]], prefix: str, numbers: Sequence[int]) -> None:
    for index, pattern in enumerate(PATTERNS5, start=1):
        add_ticket(tickets, f"{prefix}_p{index:02d}", [numbers[position] for position in pattern])


def candidate_tickets(row: Mapping[str, Any]) -> Dict[str, List[int]]:
    tickets: Dict[str, List[int]] = {}
    ming = row["ming"]
    alloc = row["alloc"]
    pool = row["pool"]
    add_ticket(tickets, "local_ming_pick", ming["pick5"])
    for index, ticket in enumerate(ming["dantuo"]["tickets"], start=1):
        add_ticket(tickets, f"local_dt_t{index:02d}", ticket)
    for key in ("single_cover_cut", "single_end2end", "single_fused", "single_weighted_fusion"):
        add_ticket(tickets, f"codex_{key}", main_ticket(alloc[key]))
    add_cover(tickets, "codex_target20", alloc["recommended_target20"])
    add_cover(tickets, "codex_cover3x9", alloc["pool_cover_3x9"])
    add_cover(tickets, "codex_cover2x10", alloc["pool_cover_2x10"])
    add_pool_patterns(tickets, "pool_quant", unique(pool["pool15_quant_mix"]["numbers"]))
    add_pool_patterns(tickets, "pool_cold", unique(pool["cold_skip_pool15"]["numbers"]))
    add_pool_patterns(tickets, "pool_super", unique(pool["pool15_super_mix"]["numbers"]))
    return tickets


def build_period_candidates(data: Mapping[str, Any], periods: Sequence[str]) -> Dict[str, Dict[str, List[int]]]:
    return {period: candidate_tickets(base.period_row(data, period)) for period in periods}


def hit_count(data: Mapping[str, Any], period: str, ticket: Sequence[int]) -> int:
    return len(set(ticket) & base.actual_set(data, period))


def metric(values: Sequence[int]) -> Dict[str, Any]:
    return {
        "n": len(values),
        "avg": round(mean(values), 4),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "max": max(values),
    }


def build_hit_table(
    data: Mapping[str, Any],
    periods: Sequence[str],
    period_candidates: Mapping[str, Mapping[str, List[int]]],
) -> Dict[str, Dict[str, int]]:
    values: Dict[str, Dict[str, int]] = defaultdict(dict)
    for period in periods:
        for name, ticket in period_candidates[period].items():
            values[name][period] = hit_count(data, period, ticket)
    return dict(values)


def top_fixed(rows: Mapping[str, Mapping[str, int]], key: str, limit: int) -> List[Dict[str, Any]]:
    metrics = [{"name": name, **metric(list(values.values()))} for name, values in rows.items() if len(values) >= MIN_FIXED_N]
    if key == "avg":
        return sorted(metrics, key=lambda row: (-row["avg"], -row["ge5"], row["name"]))[:limit]
    return sorted(metrics, key=lambda row: (-row["ge5"], -row["avg"], -row["ge4"], row["name"]))[:limit]


def oracle_values(
    periods: Sequence[str],
    period_candidates: Mapping[str, Mapping[str, List[int]]],
    hits: Mapping[str, Mapping[str, int]],
    prefixes: Sequence[str],
) -> List[int]:
    values: List[int] = []
    for period in periods:
        tickets = matching_tickets(period_candidates[period], prefixes)
        values.append(max(hits[name][period] for name in tickets))
    return values


def matching_tickets(candidates: Mapping[str, List[int]], prefixes: Sequence[str]) -> Dict[str, List[int]]:
    return {name: ticket for name, ticket in candidates.items() if any(name.startswith(prefix) for prefix in prefixes)}


def router_values(
    periods: Sequence[str],
    candidates: Mapping[str, Mapping[str, List[int]]],
    hits: Mapping[str, Mapping[str, int]],
    window: int,
    objective: str,
    prefixes: Sequence[str],
) -> Dict[str, Any]:
    values: List[int] = []
    choices: Dict[str, int] = defaultdict(int)
    for index in range(window, len(periods)):
        current = matching_tickets(candidates[periods[index]], prefixes)
        train = periods[index - window:index]
        name = choose_candidate(train, hits, current, objective)
        choices[name] += 1
        values.append(hits[name][periods[index]])
    return {"name": f"w{window}_{objective}", **metric(values), "choices": dict(choices)}


def choose_candidate(
    train: Sequence[str],
    hits: Mapping[str, Mapping[str, int]],
    current: Mapping[str, List[int]],
    objective: str,
) -> str:
    scored = []
    for name in current:
        values = history_values(train, hits, name)
        if len(values) < max(8, len(train) // 2):
            continue
        scored.append((score_values(values, objective), name))
    if not scored:
        raise ValueError(f"no candidate selected for objective={objective}")
    return sorted(scored, key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[1]))[0][1]


def history_values(
    train: Sequence[str],
    hits: Mapping[str, Mapping[str, int]],
    name: str,
) -> List[int]:
    return [hits[name][period] for period in train if period in hits[name]]


def score_values(values: Sequence[int], objective: str) -> tuple[float, float, float]:
    avg = mean(values)
    ge3 = sum(value >= 3 for value in values)
    ge4 = sum(value >= 4 for value in values)
    ge5 = sum(value >= 5 for value in values)
    if objective == "avg":
        return avg, ge4, ge5
    if objective == "ge5":
        return ge5, ge4, avg
    if objective == "ge4":
        return ge4, ge5, avg
    if objective == "burst":
        return ge5 * 100.0 + ge4 * 10.0 + ge3 + avg, ge5, ge4
    return recent_score(values, 5), recent_score(values, 4), avg


def recent_score(values: Sequence[int], threshold: int) -> float:
    score = 0.0
    for offset, value in enumerate(reversed(values)):
        if value >= threshold:
            score += 0.88**offset
    return score


def router_grid(
    periods: Sequence[str],
    candidates: Mapping[str, Mapping[str, List[int]]],
    hits: Mapping[str, Mapping[str, int]],
    prefixes: Sequence[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for window in (24, 40, 80, 120):
        for objective in ("avg", "ge5", "ge4", "burst", "recent"):
            rows.append(router_values(periods, candidates, hits, window, objective, prefixes))
    return rows


def top_routers(rows: Sequence[Mapping[str, Any]], key: str, limit: int) -> List[Mapping[str, Any]]:
    if key == "avg":
        return sorted(rows, key=lambda row: (-row["avg"], -row["ge5"], row["name"]))[:limit]
    return sorted(rows, key=lambda row: (-row["ge5"], -row["avg"], -row["ge4"], row["name"]))[:limit]


def build_report() -> Dict[str, Any]:
    data = base.load_data(base.STAGE2_ROOT)
    periods = base.aligned_periods(data, base.build_sources())
    candidates = build_period_candidates(data, periods)
    values = build_hit_table(data, periods, candidates)
    all_prefixes = ("local_", "codex_", "pool_")
    lean_prefixes = ("local_", "codex_single_", "codex_target20")
    all_routers = router_grid(periods, candidates, values, all_prefixes)
    lean_routers = router_grid(periods, candidates, values, lean_prefixes)
    return {
        "scope": [len(periods), periods[0], periods[-1]],
        "candidate_names": len(values),
        "candidate_instances_per_period": candidate_instance_summary(candidates),
        "fixed_top_avg": top_fixed(values, "avg", 12),
        "fixed_top_ge5": top_fixed(values, "ge5", 12),
        "oracle_all": metric(oracle_values(periods, candidates, values, all_prefixes)),
        "oracle_lean": metric(oracle_values(periods, candidates, values, lean_prefixes)),
        "routers_all_top_avg": top_routers(all_routers, "avg", 8),
        "routers_all_top_ge5": top_routers(all_routers, "ge5", 8),
        "routers_lean_top_avg": top_routers(lean_routers, "avg", 8),
        "routers_lean_top_ge5": top_routers(lean_routers, "ge5", 8),
    }


def candidate_instance_summary(candidates: Mapping[str, Mapping[str, List[int]]]) -> Dict[str, float]:
    counts = [len(row) for row in candidates.values()]
    return {"min": min(counts), "max": max(counts), "avg": round(mean(counts), 2)}


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Single5 Aggressive Fusion", "", f"- scope: {report['scope']}", f"- candidate_names: {report['candidate_names']}", f"- candidate_instances_per_period: {report['candidate_instances_per_period']}", ""]
    append_table(lines, "Fixed Top Avg", report["fixed_top_avg"])
    append_table(lines, "Fixed Top GE5", report["fixed_top_ge5"])
    lines += ["## Oracle Upper Bounds", "", f"- oracle_lean: {report['oracle_lean']}", f"- oracle_all: {report['oracle_all']}", ""]
    append_table(lines, "Routers Lean Top Avg", report["routers_lean_top_avg"])
    append_table(lines, "Routers Lean Top GE5", report["routers_lean_top_ge5"])
    append_table(lines, "Routers All Top Avg", report["routers_all_top_avg"])
    append_table(lines, "Routers All Top GE5", report["routers_all_top_ge5"])
    return "\n".join(lines) + "\n"


def append_table(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| name | n | avg | ge3 | ge4 | ge5 | max |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['n']} | {row['avg']} | {row['ge3']} | {row['ge4']} | {row['ge5']} | {row['max']} |")
    lines.append("")


def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
