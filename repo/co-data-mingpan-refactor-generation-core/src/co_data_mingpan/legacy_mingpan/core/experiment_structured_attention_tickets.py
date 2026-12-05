#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structure-aware ticket search on top of attention/BMA rankings."""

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
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

import experiment_playtype_profit as profit
import experiment_route_fusion_optimizer as base
from attention_bayes_kernel_core import Config, State, cold_rank, make_state, ranked_from_sources, ranked_numbers
from attention_bayes_kernel_report import current_sources


OUTPUT_DIR = base.OUTPUT_DIR
REPORT_JSON = OUTPUT_DIR / "keno8_structured_attention_tickets.json"
REPORT_MD = OUTPUT_DIR / "keno8_structured_attention_tickets.md"
PICK_SIZE = 5
NOTE_COST = profit.NOTE_COST


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def candidate_configs() -> list[Config]:
    report = read_json(OUTPUT_DIR / "keno8_attention_bayes_kernel.json")
    rows = report["top_pick5"][:4] + report["top_dantuo20"][:4] + report["top_pick10"][:2]
    configs: dict[str, Config] = {}
    for row in rows:
        cfg = Config(**row["config"])
        configs[cfg.name] = cfg
    return list(configs.values())


def unique(values: Sequence[int]) -> list[int]:
    result: list[int] = []
    for value in values:
        number = int(value)
        if number not in result and 1 <= number <= 80:
            result.append(number)
    return result


def halo(numbers: Sequence[int], radius: int) -> list[int]:
    values: list[int] = []
    for number in numbers:
        for offset in range(-radius, radius + 1):
            values.append(int(number) + offset)
    return unique(values)


def fill(common: Sequence[int], sources: Sequence[Sequence[int]], banned: Sequence[int], size: int = PICK_SIZE) -> list[int]:
    ticket = list(common)
    blocked = set(banned)
    for source in sources:
        for number in source:
            if number in ticket or number in blocked:
                continue
            ticket.append(number)
            if len(ticket) == size:
                return ticket
    raise ValueError(f"cannot fill ticket from {sources}")


def pair_from_pattern(ranked: Sequence[int], cold: Sequence[int], pattern: str) -> tuple[list[int], list[int]]:
    core = unique(ranked[:16])
    cold_front = unique(cold[:8])
    cold_wide = unique(cold[:20])
    cold_mid = unique(cold[26:36])
    hot = unique(cold[70:80])
    cluster = halo(core[:4], 2)
    anchor = cold_anchor(core, cold_wide)
    anchor_cluster = halo([anchor], 2)
    if pattern == "cold_anchor_front_cluster":
        common = [anchor]
        first = fill(common, [cold_front, core], [], PICK_SIZE)
        second = fill(common, [anchor_cluster, cluster, hot, cold_wide], first[len(common):], PICK_SIZE)
    elif pattern == "cold_anchor_front_hot":
        common = [anchor]
        first = fill(common, [cold_front, core], [], PICK_SIZE)
        second = fill(common, [hot, anchor_cluster, cold_wide, cluster], first[len(common):], PICK_SIZE)
    elif pattern == "overlap1_cold_cluster":
        common = core[:1]
        first = fill(common, [core, cold_front], [], PICK_SIZE)
        second = fill(common, [cold_front, cluster, hot, cold_wide], first[len(common):], PICK_SIZE)
    elif pattern == "overlap1_coldsplit":
        common = core[:1]
        first = fill(common, [cold_front, core], [], PICK_SIZE)
        second = fill(common, [cold_wide[5:], cold_mid, cluster, hot], first[len(common):], PICK_SIZE)
    elif pattern == "overlap2_cluster_hot":
        common = core[:2]
        first = fill(common, [core, cold_front], [], PICK_SIZE)
        second = fill(common, [cluster, hot, cold_wide], first[len(common):], PICK_SIZE)
    elif pattern == "overlap2_cold_front_mid":
        common = core[:2]
        first = fill(common, [cold_front, core], [], PICK_SIZE)
        second = fill(common, [cold_mid, cold_wide, cluster], first[len(common):], PICK_SIZE)
    elif pattern == "overlap1_core_vs_cold5":
        common = core[:1]
        first = fill(common, [core], [], PICK_SIZE)
        second = fill(common, [cold_front, cold_wide], first[len(common):], PICK_SIZE)
    else:
        common = core[:2]
        first = fill(common, [core], [], PICK_SIZE)
        second = fill(common, [cold_front, cluster], first[len(common):], PICK_SIZE)
    return first, second


def cold_anchor(core: Sequence[int], cold_values: Sequence[int]) -> int:
    cold_set = set(cold_values)
    for number in core:
        if number in cold_set:
            return number
    return int(core[0])


def dantuo_from_pattern(ranked: Sequence[int], cold: Sequence[int], pattern: str) -> tuple[list[int], list[int]]:
    core = unique(ranked[:16])
    cold_front = unique(cold[:12])
    cold_mid = unique(cold[26:36])
    cluster = halo(core[:4], 2)
    anchor = cold_anchor(core, cold_front)
    if pattern == "dt2_cold_anchor_cluster":
        dan = fill([anchor], [core], [], 2)
        tuo = fill([], [halo([anchor], 2), cluster, cold_front, core], dan, PICK_SIZE)
    elif pattern == "dt2_cold_anchor_front":
        dan = fill([anchor], [cold_front, core], [], 2)
        tuo = fill([], [core, cold_front, cluster], dan, PICK_SIZE)
    elif pattern == "dt2_top2_cluster":
        dan = core[:2]
        tuo = fill([], [cluster, core, cold_front], dan, PICK_SIZE)
    elif pattern == "dt2_top1_cold1":
        dan = fill(core[:1], [cold_front], [], 2)
        tuo = fill([], [core, cluster, cold_front], dan, PICK_SIZE)
    elif pattern == "dt2_top1_mid1":
        dan = fill(core[:1], [cold_mid], [], 2)
        tuo = fill([], [core, cold_front, cluster], dan, PICK_SIZE)
    else:
        dan = core[:3]
        tuo = fill([], [cold_front, cluster, core], dan, PICK_SIZE)
    return dan, tuo


def expanded(dan: Sequence[int], tuo: Sequence[int]) -> list[list[int]]:
    choose = PICK_SIZE - len(dan)
    tickets = [list(dan) + list(combo) for combo in itertools.combinations(tuo, choose)]
    if len(tickets) > 10:
        raise ValueError(f"too many dantuo tickets: {len(tickets)}")
    return tickets


def prize(hit: int) -> float:
    return float(profit.PAYOUTS[PICK_SIZE].get(hit, 0.0))


def pair_metrics(state: State, periods: Sequence[str], pairs: Sequence[tuple[list[int], list[int]]]) -> dict[str, Any]:
    best_hits: list[int] = []
    payouts: list[float] = []
    for period, pair in zip(periods, pairs):
        actual = base.actual_set(state.data, period)
        hits = [len(set(ticket) & actual) for ticket in pair]
        best_hits.append(max(hits))
        payouts.append(sum(prize(hit) for hit in hits))
    return summarize(best_hits, payouts, NOTE_COST * 2)


def dantuo_metrics(state: State, periods: Sequence[str], packs: Sequence[Sequence[Sequence[int]]]) -> dict[str, Any]:
    best_hits: list[int] = []
    payouts: list[float] = []
    for period, tickets in zip(periods, packs):
        actual = base.actual_set(state.data, period)
        hits = [len(set(ticket) & actual) for ticket in tickets]
        best_hits.append(max(hits))
        payouts.append(sum(prize(hit) for hit in hits))
    return summarize(best_hits, payouts, NOTE_COST * len(packs[0]))


def summarize(best_hits: Sequence[int], payouts: Sequence[float], cost_each: float) -> dict[str, Any]:
    cost = cost_each * len(best_hits)
    payout = sum(payouts)
    return {
        "n": len(best_hits), "avg_best": round(mean(best_hits), 4),
        "ge3": sum(hit >= 3 for hit in best_hits), "ge4": sum(hit >= 4 for hit in best_hits),
        "ge5": sum(hit >= 5 for hit in best_hits), "payout": round(payout, 2),
        "cost": round(cost, 2), "net": round(payout - cost, 2),
        "roi": round(payout / cost, 4), "exact_best": {hit: best_hits.count(hit) for hit in range(6)},
    }


def ranked_periods(state: State, cfg: Config) -> tuple[list[str], list[list[int]], list[list[int]]]:
    start = max(cfg.window, 50)
    periods = state.periods[start:]
    ranked = [ranked_numbers(state, index, cfg) for index in range(start, len(state.periods))]
    cold = [cold_rank(state, index) for index in range(start, len(state.periods))]
    return periods, ranked, cold


def evaluate_pair(state: State, cfg: Config, pattern: str) -> dict[str, Any]:
    periods, ranked, cold = ranked_periods(state, cfg)
    pairs = [pair_from_pattern(r, c, pattern) for r, c in zip(ranked, cold)]
    current = pair_from_pattern(current_ranked(state, cfg), cold_rank(state, len(state.periods)), pattern)
    return {"name": f"{cfg.name}:{pattern}", "config": cfg.name, "pattern": pattern, "current": current, **pair_metrics(state, periods, pairs)}


def evaluate_dantuo(state: State, cfg: Config, pattern: str) -> dict[str, Any]:
    periods, ranked, cold = ranked_periods(state, cfg)
    dt = [dantuo_from_pattern(r, c, pattern) for r, c in zip(ranked, cold)]
    packs = [expanded(dan, tuo) for dan, tuo in dt]
    current = dantuo_from_pattern(current_ranked(state, cfg), cold_rank(state, len(state.periods)), pattern)
    return {"name": f"{cfg.name}:{pattern}", "config": cfg.name, "pattern": pattern, "current": current, **dantuo_metrics(state, periods, packs)}


def current_ranked(state: State, cfg: Config) -> list[int]:
    return ranked_from_sources(state, len(state.periods), cfg, current_sources(cfg.depth))


def build_report() -> dict[str, Any]:
    state = make_state()
    pairs = [evaluate_pair(state, cfg, pattern) for cfg in candidate_configs() for pattern in pair_patterns()]
    dantuo = [evaluate_dantuo(state, cfg, pattern) for cfg in candidate_configs() for pattern in dantuo_patterns()]
    return {
        "scope": [len(state.periods), state.periods[0], state.periods[-1]],
        "model": model_notes(),
        "pair_patterns": pair_patterns(),
        "dantuo_patterns": dantuo_patterns(),
        "top_pairs": dedupe_rows(sorted(pairs, key=rank_pair))[:12],
        "top_dantuo": dedupe_rows(sorted(dantuo, key=rank_dantuo))[:12],
    }


def dedupe_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (str(row["pattern"]), str(row["current"]))
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(row))
    return result
def pair_patterns() -> list[str]:
    return ["cold_anchor_front_cluster", "cold_anchor_front_hot", "overlap1_cold_cluster", "overlap1_coldsplit", "overlap2_cluster_hot", "overlap2_cold_front_mid", "overlap1_core_vs_cold5", "overlap2_original"]

def dantuo_patterns() -> list[str]:
    return ["dt2_cold_anchor_cluster", "dt2_cold_anchor_front", "dt2_top2_cluster", "dt2_top1_cold1", "dt2_top1_mid1", "dt3_top3_cold"]

def rank_pair(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return -row["ge5"], -row["roi"], -row["avg_best"], row["name"]

def rank_dantuo(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return -row["ge5"], -row["roi"], -row["avg_best"], row["name"]

def model_notes() -> dict[str, str]:
    return {
        "overlap_cap": "两注结构票公共号限制在1或2个，避免一个冷号拖垮两张票。",
        "cold_split": "Cold50 不只看前5，分 front/mid/wide/hot 多段抽样。",
        "cluster": "围绕模型高分号码做 +-1/+-2 邻号区域补位。",
        "cold_anchor": "公共号优先取模型高分与 Cold50 前段交集，降低 4/5 这类纯模型胆误伤。",
        "dantuo_risk": "同时测试 top2 胆、top1+cold 胆、top1+mid 胆与3胆结构。",
    }
def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")
def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Structured Attention Tickets", "", f"- scope: {report['scope']}", ""]
    lines.extend(f"- {key}: {value}" for key, value in report["model"].items())
    lines.append("")
    append_rows(lines, "Top Two-Ticket 20-yuan-5x Equivalent", report["top_pairs"])
    append_rows(lines, "Top Dantuo 20-yuan", report["top_dantuo"])
    return "\n".join(lines) + "\n"
def append_rows(lines: list[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| pattern | current | n | avg_best | ge5/ge4/ge3 | net | roi |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['pattern']} | {row['current']} | {row['n']} | {row['avg_best']} | {row['ge5']}/{row['ge4']}/{row['ge3']} | {row['net']} | {row['roi']} |")
    lines.append("")
def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
