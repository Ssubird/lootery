#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Profit-oriented Keno8 playtype backtest."""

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


import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Mapping

import experiment_route_fusion_optimizer as base
import experiment_single5_aggressive_fusion as single5


OUTPUT_DIR = base.OUTPUT_DIR
REPORT_JSON = OUTPUT_DIR / "keno8_playtype_profit.json"
REPORT_MD = OUTPUT_DIR / "keno8_playtype_profit.md"
NOTE_COST = 2.0
PAYOUTS = {
    1: {1: 4.6},
    2: {2: 19.0},
    3: {3: 53.0, 2: 3.0},
    4: {4: 100.0, 3: 5.0, 2: 3.0},
    5: {5: 1000.0, 4: 20.0, 3: 3.0},
    6: {6: 2880.0, 5: 30.0, 4: 10.0, 3: 3.0},
    7: {7: 8500.0, 6: 300.0, 5: 30.0, 4: 4.0, 0: 2.0},
    8: {8: 50000.0, 7: 800.0, 6: 88.0, 5: 10.0, 4: 3.0, 0: 2.0},
    9: {9: 300000.0, 8: 2000.0, 7: 200.0, 6: 20.0, 5: 5.0, 4: 3.0, 0: 2.0},
    10: {10: 5000000.0, 9: 8000.0, 8: 800.0, 7: 80.0, 6: 5.0, 5: 3.0, 0: 2.0},
}


RankGetter = Callable[[Mapping[str, Any]], List[int]]


def unique(numbers: Iterable[Any]) -> List[int]:
    result: List[int] = []
    for value in numbers:
        number = int(value)
        if number not in result:
            result.append(number)
    return result


def path_numbers(row: Mapping[str, Any], *keys: str) -> List[int]:
    node: Any = row
    for key in keys:
        node = node[key]
    return unique(node)


def joined_numbers(row: Mapping[str, Any], key: str) -> List[int]:
    node = row[key]
    return unique(node.get("dan", []) + node.get("tuo", []))


def main_ticket(row: Mapping[str, Any], key: str) -> List[int]:
    return unique(row[key]["tickets"]["main"])


def build_sources() -> Dict[str, RankGetter]:
    return {
        "local_ming_pool": lambda row: path_numbers(row["ming"], "pool15"),
        "local_ming_pick": lambda row: path_numbers(row["ming"], "pick5"),
        "local_ming_dantuo": lambda row: joined_numbers(row["ming"], "dantuo"),
        "codex_target20": lambda row: joined_numbers(row["alloc"], "recommended_target20"),
        "codex_cover3x9": lambda row: joined_numbers(row["alloc"], "pool_cover_3x9"),
        "codex_cover2x10": lambda row: joined_numbers(row["alloc"], "pool_cover_2x10"),
        "codex_single_cover": lambda row: main_ticket(row["alloc"], "single_cover_cut"),
        "codex_single_fused": lambda row: main_ticket(row["alloc"], "single_fused"),
        "codex_single_weighted": lambda row: main_ticket(row["alloc"], "single_weighted_fusion"),
        "codex_single_end2end": lambda row: main_ticket(row["alloc"], "single_end2end"),
        "pool_quant15": lambda row: path_numbers(row["pool"], "pool15_quant_mix", "numbers"),
        "pool_super15": lambda row: path_numbers(row["pool"], "pool15_super_mix", "numbers"),
        "pool_cold15": lambda row: path_numbers(row["pool"], "cold_skip_pool15", "numbers"),
        "pool_stage1": lambda row: path_numbers(row["pool"], "stage1_pool15", "numbers"),
    }


def random_stats() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for playtype in range(1, 11):
        expected = sum(hit_probability(playtype, hits) * prize for hits, prize in PAYOUTS[playtype].items())
        full = hit_probability(playtype, playtype)
        rows.append({
            "playtype": playtype,
            "expected_payout": round(expected, 4),
            "rtp": round(expected / NOTE_COST, 4),
            "full_1_in": round(1.0 / full),
        })
    return rows


def hit_probability(playtype: int, hits: int) -> float:
    return math.comb(20, hits) * math.comb(60, playtype - hits) / math.comb(80, playtype)


def evaluate_source(data: Mapping[str, Any], periods: List[str], playtype: int, name: str, getter: RankGetter) -> Dict[str, Any] | None:
    values: List[int] = []
    for period in periods:
        row = base.period_row(data, period)
        numbers = getter(row)
        if len(numbers) < playtype:
            return None
        values.append(len(set(numbers[:playtype]) & base.actual_set(data, period)))
    return payout_row(playtype, name, values)


def payout_row(playtype: int, name: str, values: List[int]) -> Dict[str, Any]:
    exact = {hits: values.count(hits) for hits in range(playtype + 1)}
    payout = sum(PAYOUTS[playtype].get(hits, 0.0) * count for hits, count in exact.items())
    cost = NOTE_COST * len(values)
    return {
        "playtype": playtype,
        "name": name,
        "n": len(values),
        "avg_hits": round(mean(values), 4),
        "full": exact[playtype],
        "ge8": sum(value >= 8 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "payout": round(payout, 2),
        "cost": round(cost, 2),
        "net": round(payout - cost, 2),
        "roi": round(payout / cost, 4),
        "exact": exact,
    }


def evaluate_playtypes(data: Mapping[str, Any], periods: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for playtype in range(1, 11):
        for name, getter in build_sources().items():
            row = evaluate_source(data, periods, playtype, name, getter)
            if row:
                rows.append(row)
    return rows


def best_by_playtype(rows: List[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    result: List[Mapping[str, Any]] = []
    for playtype in range(1, 11):
        choices = [row for row in rows if row["playtype"] == playtype]
        result.append(max(choices, key=lambda row: (row["net"], row["full"], row["avg_hits"])))
    return result


def top_pick10(rows: List[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    choices = [row for row in rows if row["playtype"] == 10]
    return sorted(choices, key=lambda row: (-row["net"], -row["avg_hits"], row["name"]))[:8]


def evaluate_single5_candidates(data: Mapping[str, Any], periods: List[str]) -> List[Dict[str, Any]]:
    candidates = single5.build_period_candidates(data, periods)
    hits = single5.build_hit_table(data, periods, candidates)
    rows = [payout_row(5, name, [period_hits[period] for period in periods]) for name, period_hits in hits.items() if len(period_hits) == len(periods)]
    return sorted(rows, key=lambda row: (-row["net"], -row["full"], row["name"]))[:12]


def scale_row(row: Mapping[str, Any], multiplier: int) -> Dict[str, Any]:
    return {
        "name": row["name"],
        "playtype": row["playtype"],
        "cost": round(row["cost"] * multiplier, 2),
        "payout": round(row["payout"] * multiplier, 2),
        "net": round(row["net"] * multiplier, 2),
        "roi": row["roi"],
    }


def build_report() -> Dict[str, Any]:
    data = base.load_data(base.STAGE2_ROOT)
    periods = base.aligned_periods(data, base.build_sources())
    play_rows = evaluate_playtypes(data, periods)
    single_rows = evaluate_single5_candidates(data, periods)
    best_rows = best_by_playtype(play_rows)
    return {
        "scope": [len(periods), periods[0], periods[-1]],
        "note_cost": NOTE_COST,
        "payout_source": "China Welfare Lottery Happy 8 public prize table",
        "random": random_stats(),
        "best_by_playtype": best_rows,
        "top_pick10": top_pick10(play_rows),
        "single5_top_profit": single_rows,
        "five_multiplier_examples": [scale_row(row, 5) for row in [single_rows[0], best_rows[9]]],
    }


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Playtype Profit Backtest", "", f"- scope: {report['scope']}", f"- note_cost: {report['note_cost']}", f"- payout_source: {report['payout_source']}", ""]
    append_random(lines, report["random"])
    append_rows(lines, "Best By Playtype", report["best_by_playtype"])
    append_rows(lines, "Top Pick10", report["top_pick10"])
    append_rows(lines, "Single5 Candidate Top Profit", report["single5_top_profit"])
    lines += ["## Five Multiplier Examples", "", "| name | playtype | cost | payout | net | roi |", "|---|---:|---:|---:|---:|---:|"]
    for row in report["five_multiplier_examples"]:
        lines.append(f"| {row['name']} | {row['playtype']} | {row['cost']} | {row['payout']} | {row['net']} | {row['roi']} |")
    lines.append("")
    return "\n".join(lines)


def append_random(lines: List[str], rows: List[Mapping[str, Any]]) -> None:
    lines += ["## Random Baseline", "", "| playtype | expected_payout | rtp | full_1_in |", "|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['playtype']} | {row['expected_payout']} | {row['rtp']} | {row['full_1_in']} |")
    lines.append("")


def append_rows(lines: List[str], title: str, rows: List[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| play | name | avg | full | ge8 | ge5 | payout | cost | net | roi |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['playtype']} | {row['name']} | {row['avg_hits']} | {row['full']} | {row['ge8']} | {row['ge5']} | {row['payout']} | {row['cost']} | {row['net']} | {row['roi']} |")
    lines.append("")


def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
