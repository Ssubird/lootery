#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Neighborhood-kernel fusion for Keno8 source ranks."""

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
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import experiment_playtype_profit as profit
import experiment_route_fusion_optimizer as base


OUTPUT_DIR = base.OUTPUT_DIR
REPORT_JSON = OUTPUT_DIR / "keno8_neighborhood_kernel_fusion.json"
REPORT_MD = OUTPUT_DIR / "keno8_neighborhood_kernel_fusion.md"
WINDOWS = (40, 80)
DEPTH = 12
NUMBER_MIN = 1
NUMBER_MAX = 80
KERNELS = {
    "exact": {0: 1.0},
    "near1": {-1: 0.35, 0: 1.0, 1: 0.35},
    "near2": {-2: 0.18, -1: 0.35, 0: 1.0, 1: 0.35, 2: 0.18},
    "halo2": {-2: 0.28, -1: 0.42, 0: 0.65, 1: 0.42, 2: 0.28},
    "up": {0: 0.8, 1: 0.55, 2: 0.3},
    "down": {-2: 0.3, -1: 0.55, 0: 0.8},
}


@dataclass(frozen=True)
class KernelConfig:
    name: str
    window: int
    kernel_name: str
    local_boost: float
    dual_bonus: float
    learned_weights: bool
    zone_limit: int | None = None


def source_family(name: str) -> str:
    if name.startswith("local_"):
        return "local"
    if name.startswith("pool_"):
        return "pool"
    return "codex"


def family_base_weight(family: str) -> float:
    return {"codex": 1.0, "local": 0.72, "pool": 0.55}[family]


def build_configs() -> List[KernelConfig]:
    rows: List[KernelConfig] = []
    for window in WINDOWS:
        for kernel in KERNELS:
            for local_boost in (0.0, 0.7):
                for dual_bonus in (0.0, 0.45):
                    rows.append(KernelConfig(f"w{window}_{kernel}_lb{local_boost}_db{dual_bonus}", window, kernel, local_boost, dual_bonus, False))
                    if kernel in ("exact", "near2", "halo2"):
                        rows.append(KernelConfig(f"w{window}_{kernel}_lb{local_boost}_db{dual_bonus}_learn", window, kernel, local_boost, dual_bonus, True))
    return rows


def rank_weight(index: int, depth: int) -> float:
    return (depth - index) / depth


def learned_source_weights(
    data: Mapping[str, Any],
    periods: Sequence[str],
    sources: Mapping[str, profit.RankGetter],
) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    for name, getter in sources.items():
        hits = 0
        total = 0
        for period in periods:
            numbers = getter(base.period_row(data, period))[:DEPTH]
            actual = base.actual_set(data, period)
            hits += sum(1 for number in numbers if number in actual)
            total += len(numbers)
        rate = (hits + 3.0) / (total + 12.0)
        weights[name] = family_base_weight(source_family(name)) * (rate / 0.25)
    return weights


def score_numbers(
    row: Mapping[str, Any],
    sources: Mapping[str, profit.RankGetter],
    config: KernelConfig,
    source_weights: Mapping[str, float],
) -> Dict[int, float]:
    scores: Dict[int, float] = defaultdict(float)
    exact_support: Dict[int, set[str]] = defaultdict(set)
    neighborhood_support: Dict[int, set[str]] = defaultdict(set)
    kernel = KERNELS[config.kernel_name]
    for name, getter in sources.items():
        add_source_scores(scores, exact_support, neighborhood_support, row, name, getter, kernel, source_weights[name])
    add_refinement(scores, exact_support, neighborhood_support, config)
    return dict(scores)


def add_source_scores(
    scores: Dict[int, float],
    exact_support: Dict[int, set[str]],
    neighborhood_support: Dict[int, set[str]],
    row: Mapping[str, Any],
    name: str,
    getter: profit.RankGetter,
    kernel: Mapping[int, float],
    source_weight: float,
) -> None:
    numbers = getter(row)[:DEPTH]
    for index, number in enumerate(numbers):
        weight = source_weight * rank_weight(index, len(numbers))
        exact_support[number].add(source_family(name))
        for offset, kernel_weight in kernel.items():
            candidate = number + offset
            if NUMBER_MIN <= candidate <= NUMBER_MAX:
                scores[candidate] += weight * kernel_weight
                neighborhood_support[candidate].add(source_family(name))


def add_refinement(
    scores: Dict[int, float],
    exact_support: Mapping[int, set[str]],
    neighborhood_support: Mapping[int, set[str]],
    config: KernelConfig,
) -> None:
    for number in list(scores):
        families = exact_support.get(number, set())
        if "local" in families:
            scores[number] += config.local_boost
        if len(neighborhood_support.get(number, set())) > 1:
            scores[number] += config.dual_bonus


def select_numbers(scores: Mapping[int, float], playtype: int, zone_limit: int | None) -> List[int]:
    ranked = [number for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
    if zone_limit is None:
        return ranked[:playtype]
    selected: List[int] = []
    zones: Dict[int, int] = defaultdict(int)
    for number in ranked:
        zone = (number - 1) // 10
        if zones[zone] >= zone_limit:
            continue
        selected.append(number)
        zones[zone] += 1
        if len(selected) == playtype:
            return selected
    return ranked[:playtype]


def evaluate_config(
    data: Mapping[str, Any],
    periods: Sequence[str],
    sources: Mapping[str, profit.RankGetter],
    config: KernelConfig,
    playtype: int,
) -> List[int]:
    values: List[int] = []
    static_weights = {name: family_base_weight(source_family(name)) for name in sources}
    for index in range(config.window, len(periods)):
        train = periods[index - config.window:index]
        weights = learned_source_weights(data, train, sources) if config.learned_weights else static_weights
        row = base.period_row(data, periods[index])
        scores = score_numbers(row, sources, config, weights)
        ticket = select_numbers(scores, playtype, config.zone_limit)
        values.append(len(set(ticket) & base.actual_set(data, periods[index])))
    return values


def neighborhood_evidence(
    data: Mapping[str, Any],
    periods: Sequence[str],
    sources: Mapping[str, profit.RankGetter],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for name, getter in sources.items():
        exact = near1 = near2 = total = 0
        for period in periods:
            actual = base.actual_set(data, period)
            for number in getter(base.period_row(data, period))[:DEPTH]:
                total += 1
                exact += int(number in actual)
                near1 += int(any(number + offset in actual for offset in (-1, 0, 1)))
                near2 += int(any(number + offset in actual for offset in (-2, -1, 0, 1, 2)))
        rows.append({"name": name, "exact": round(exact / total, 4), "near1": round(near1 / total, 4), "near2": round(near2 / total, 4)})
    return sorted(rows, key=lambda row: (-row["exact"], row["name"]))


def random_near_probability(radius: int) -> float:
    size = radius * 2 + 1
    miss = 1.0
    for index in range(size):
        miss *= (60 - index) / (80 - index)
    return 1.0 - miss


def evaluate_all(data: Mapping[str, Any], periods: Sequence[str]) -> Dict[int, List[Dict[str, Any]]]:
    sources = profit.build_sources()
    result: Dict[int, List[Dict[str, Any]]] = {}
    for playtype in range(1, 11):
        rows: List[Dict[str, Any]] = []
        for config in build_configs():
            values = evaluate_config(data, periods, sources, config, playtype)
            rows.append(profit.payout_row(playtype, config.name, values))
        result[playtype] = sorted(rows, key=lambda row: (-row["net"], -row["full"], -row["avg_hits"], row["name"]))[:10]
    return result


def current_ticket(config_name: str, playtype: int) -> List[int]:
    report = profit.base.read_json(OUTPUT_DIR / "keno8_current_fusion_recommendation.json")
    ranked = [int(row["number"]) for row in report["ranked_top20"]]
    virtual = report["virtual_cover2x10"]["dan"] + report["virtual_cover2x10"]["tuo"]
    if "near" in config_name or "halo" in config_name:
        seed = profit.unique(virtual + ranked)
    else:
        seed = profit.unique(ranked + virtual)
    return seed[:playtype]


def build_report() -> Dict[str, Any]:
    data = base.load_data(base.STAGE2_ROOT)
    periods = base.aligned_periods(data, base.build_sources())
    sources = profit.build_sources()
    by_play = evaluate_all(data, periods)
    best_pick5 = by_play[5][0]
    best_pick10 = by_play[10][0]
    return {
        "scope": [len(periods), periods[0], periods[-1]],
        "depth": DEPTH,
        "random_near": {"exact": 0.25, "near1": round(random_near_probability(1), 4), "near2": round(random_near_probability(2), 4)},
        "neighborhood_evidence": neighborhood_evidence(data, periods, sources)[:14],
        "top_by_playtype": {play: rows for play, rows in by_play.items()},
        "summary": [rows[0] for _, rows in sorted(by_play.items())],
        "current_pick5_from_best_kernel": {"config": best_pick5["name"], "ticket": current_ticket(best_pick5["name"], 5)},
        "current_pick10_from_best_kernel": {"config": best_pick10["name"], "ticket": current_ticket(best_pick10["name"], 10)},
    }


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Neighborhood Kernel Fusion", "", f"- scope: {report['scope']}", f"- depth: {report['depth']}", f"- random_near: {report['random_near']}", ""]
    append_near(lines, report["neighborhood_evidence"])
    append_rows(lines, "Summary Best Kernel By Playtype", report["summary"])
    append_rows(lines, "Pick5 Kernel Top", report["top_by_playtype"][5])
    append_rows(lines, "Pick10 Kernel Top", report["top_by_playtype"][10])
    lines += ["## Current Kernel Tickets", "", f"- pick5: {report['current_pick5_from_best_kernel']}", f"- pick10: {report['current_pick10_from_best_kernel']}", ""]
    return "\n".join(lines)


def append_near(lines: List[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Neighborhood Evidence", "", "| source | exact | near1 | near2 |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['exact']} | {row['near1']} | {row['near2']} |")
    lines.append("")


def append_rows(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| play | name | n | avg | full | ge8 | ge5 | payout | cost | net | roi |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['playtype']} | {row['name']} | {row['n']} | {row['avg_hits']} | {row['full']} | {row['ge8']} | {row['ge5']} | {row['payout']} | {row['cost']} | {row['net']} | {row['roi']} |")
    lines.append("")


def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
