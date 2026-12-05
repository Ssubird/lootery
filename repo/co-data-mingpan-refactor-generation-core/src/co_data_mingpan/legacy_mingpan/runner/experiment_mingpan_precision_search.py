#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Precision search for pure mingpan Keno8 pick5 tickets."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True


import itertools
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "mingpan_precision"
REPORT_JSON = OUTPUT_DIR / "keno8_mingpan_precision_search.json"
REPORT_MD = OUTPUT_DIR / "keno8_mingpan_precision_search.md"
NOTE_COST = 2.0
PAYOUTS = {5: 1000.0, 4: 20.0, 3: 3.0}
WINDOWS = (12, 40, 100)
SOURCES = {"ranked_pool": 15, "top_ranked": 15}
DEFAULT_POOL_SLOTS = (6, 7, 10, 11, 13)
OFFSETS = (-2, -1, 0, 1, 2)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def unique(values: Iterable[int]) -> List[int]:
    result: List[int] = []
    for value in values:
        number = int(value)
        if number not in result and 1 <= number <= 80:
            result.append(number)
    return result


def hit_count(ticket: Sequence[int], row: Mapping[str, Any]) -> int:
    return len(set(ticket) & set(row["actual_numbers"]))


def payout(values: Sequence[int]) -> float:
    return sum(PAYOUTS.get(value, 0.0) for value in values)


def payout_row(name: str, values: Sequence[int]) -> Dict[str, Any]:
    cost = NOTE_COST * len(values)
    exact = {hit: values.count(hit) for hit in range(6)}
    paid = payout(values)
    return {
        "name": name,
        "n": len(values),
        "avg_hits": round(mean(values), 4),
        "full": exact[5],
        "ge4": sum(value >= 4 for value in values),
        "ge3": sum(value >= 3 for value in values),
        "payout": round(paid, 2),
        "cost": round(cost, 2),
        "net": round(paid - cost, 2),
        "roi": round(paid / cost, 4) if cost else 0.0,
        "exact": exact,
    }


def ticket_by_positions(row: Mapping[str, Any], source: str, positions: Sequence[int]) -> List[int]:
    numbers = row[source]
    if len(numbers) <= max(positions):
        raise ValueError(f"{source} has {len(numbers)} numbers, needs {max(positions) + 1}")
    return [int(numbers[index]) for index in positions]


def offset_ticket(row: Mapping[str, Any], positions: Sequence[int], offsets: Sequence[int]) -> List[int]:
    base = ticket_by_positions(row, "ranked_pool", positions)
    ticket = unique(number + offset for number, offset in zip(base, offsets))
    return fill_ticket(ticket, row["ranked_pool"])


def fill_ticket(ticket: Sequence[int], fallback: Sequence[int]) -> List[int]:
    result = unique(ticket)
    for number in fallback:
        if len(result) == 5:
            return result
        if int(number) not in result:
            result.append(int(number))
    if len(result) != 5:
        raise ValueError(f"cannot build 5-number ticket: {result}")
    return result


def templates(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for source, depth in SOURCES.items():
        for positions in itertools.combinations(range(depth), 5):
            name = f"{source}_pos_{'-'.join(str(pos + 1) for pos in positions)}"
            values = [hit_count(ticket_by_positions(row, source, positions), row) for row in rows]
            result.append({"name": name, "source": source, "positions": positions, "values": values})
    return result


def offset_templates(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for offsets in itertools.product(OFFSETS, repeat=5):
        name = "ranked_pool_default_offsets_" + "_".join(signed(offset) for offset in offsets)
        values = [hit_count(offset_ticket(row, DEFAULT_POOL_SLOTS, offsets), row) for row in rows]
        result.append({"name": name, "source": "ranked_pool", "positions": DEFAULT_POOL_SLOTS, "offsets": offsets, "values": values})
    return result


def signed(value: int) -> str:
    return f"p{value}" if value >= 0 else f"m{abs(value)}"


def top_fixed(rows: Sequence[Mapping[str, Any]], items: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for size in (*WINDOWS, len(rows)):
        scored = [template_metric(item, size) for item in items]
        key = "all" if size == len(rows) else str(size)
        result[key] = sorted(scored, key=sort_key)[:8]
    return result


def template_metric(item: Mapping[str, Any], size: int) -> Dict[str, Any]:
    values = list(item["values"][-size:])
    row = payout_row(str(item["name"]), values)
    row["source"] = item["source"]
    row["positions"] = [int(pos) + 1 for pos in item["positions"]]
    if "offsets" in item:
        row["offsets"] = list(item["offsets"])
    return row


def sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (-float(row["net"]), -int(row["full"]), -float(row["avg_hits"]), str(row["name"]))


def walk_forward(items: Sequence[Mapping[str, Any]], window: int, objective: str) -> Dict[str, Any]:
    if not items:
        raise ValueError("no templates to route")
    count = len(items[0]["values"])
    values: List[int] = []
    choices: Dict[str, int] = {}
    for index in range(window, count):
        chosen = choose_item(items, index - window, index, objective)
        choices[str(chosen["name"])] = choices.get(str(chosen["name"]), 0) + 1
        values.append(int(chosen["values"][index]))
    row = payout_row(f"w{window}_{objective}", values)
    row["choices"] = dict(sorted(choices.items(), key=lambda item: (-item[1], item[0]))[:8])
    return row


def choose_item(items: Sequence[Mapping[str, Any]], start: int, end: int, objective: str) -> Mapping[str, Any]:
    return sorted(items, key=lambda item: route_key(item, start, end, objective))[0]


def route_key(item: Mapping[str, Any], start: int, end: int, objective: str) -> tuple[Any, ...]:
    values = list(item["values"][start:end])
    row = payout_row(str(item["name"]), values)
    if objective == "profit":
        return sort_key(row)
    if objective == "full":
        return (-int(row["full"]), -int(row["ge4"]), -float(row["avg_hits"]), str(row["name"]))
    return (-float(row["avg_hits"]), -int(row["ge4"]), -int(row["full"]), str(row["name"]))


def current_ticket(current: Mapping[str, Any], row: Mapping[str, Any]) -> List[int]:
    if "offsets" in row:
        return offset_ticket(current, [pos - 1 for pos in row["positions"]], row["offsets"])
    return ticket_by_positions(current, row["source"], [pos - 1 for pos in row["positions"]])


def current_context() -> Dict[str, Any]:
    pred = read_json(PROJECT_ROOT / "reports/mingpan_prediction/keno8_prediction.json")
    top = [int(row["number"]) for row in pred["top_ranked"]]
    return {
        "period": pred["target"]["period"],
        "ranked_pool": pred["play_suggestions"]["ranked_pool"],
        "top_ranked": top,
    }


def build_report() -> Dict[str, Any]:
    validation = read_json(PROJECT_ROOT / "reports/mingpan_last180/keno8_validation.json")
    rows = validation["rows"]
    base_items = templates(rows)
    offset_items = offset_templates(rows)
    fixed = top_fixed(rows, base_items)
    offset = top_fixed(rows, offset_items)
    walk = [{"window": w, "objective": obj, **walk_forward(base_items, w, obj)} for w in WINDOWS for obj in ("profit", "avg", "full")]
    offset_walk = [{"window": w, "objective": obj, **walk_forward(offset_items, w, obj)} for w in WINDOWS for obj in ("profit", "avg", "full")]
    current = current_context()
    current_rows = current_recommendations(current, fixed, offset)
    return {"scope": validation_scope(validation), "fixed_top": fixed, "offset_top": offset, "walk_forward": walk, "offset_walk_forward": offset_walk, "current": current_rows}


def current_recommendations(current: Mapping[str, Any], fixed: Mapping[str, List[Dict[str, Any]]], offset: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    fixed_row = fixed["100"][0]
    offset_row = offset["40"][0]
    return {
        "period": current["period"],
        "fixed_last100_profit": {"template": fixed_row, "ticket": current_ticket(current, fixed_row)},
        "offset_last40_profit": {"template": offset_row, "ticket": current_ticket(current, offset_row)},
    }


def validation_scope(report: Mapping[str, Any]) -> List[Any]:
    rows = report["rows"]
    return [len(rows), rows[0]["period"], rows[-1]["period"]]


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Mingpan Precision Search", "", f"- scope: {report['scope']}", ""]
    append_current(lines, report["current"])
    append_rows(lines, "Fixed Template Top 100", report["fixed_top"]["100"])
    append_rows(lines, "Offset Template Top 40", report["offset_top"]["40"])
    append_rows(lines, "Walk Forward", report["walk_forward"])
    append_rows(lines, "Offset Walk Forward", report["offset_walk_forward"])
    append_notes(lines)
    return "\n".join(lines) + "\n"


def append_current(lines: List[str], current: Mapping[str, Any]) -> None:
    lines += ["## Current Precision Tickets", "", f"- period: {current['period']}", f"- fixed_last100_profit: {current['fixed_last100_profit']['ticket']}", f"- offset_last40_profit: {current['offset_last40_profit']['ticket']}", ""]


def append_rows(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| name | n | avg | full | ge4 | ge3 | payout | cost | net | roi |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows[:10]:
        lines.append(f"| {row['name']} | {row['n']} | {row['avg_hits']} | {row['full']} | {row['ge4']} | {row['ge3']} | {row['payout']} | {row['cost']} | {row['net']} | {row['roi']} |")
    lines.append("")


def append_notes(lines: List[str]) -> None:
    lines += ["## 参数说明", "", "- fixed: 在 ranked_pool/top_ranked 的前15名里枚举5个位置。", "- offset: 以当前命盘默认槽位为区域中心，逐位测试 -2,-1,0,+1,+2 的号码偏移。", "- walk_forward: 每期只用之前窗口选择模板，再验证下一期。", "- net=payout-cost, roi=payout/cost, 单注成本2元，选5奖金为5中1000、4中20、3中3。", ""]


def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
