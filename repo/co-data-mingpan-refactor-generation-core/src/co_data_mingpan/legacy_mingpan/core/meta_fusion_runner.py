#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scoring and reporting for report-only meta-fusion experiments."""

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


import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Mapping, Sequence, Set

from mingpan_data_utils import TAIL_COUNT, zone
from meta_fusion_data import (
    PICK_SOURCES,
    POOL_SOURCES,
    PROJECT_ROOT,
    aligned_periods,
    build_actuals,
    build_tail_contexts,
    hit_count,
    load_reports,
    recent_stats,
    source_numbers,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
TAIL_CONTEXTS: Dict[str, Dict[str, Set[int]]] = {}


@dataclass(frozen=True, kw_only=True)
class Config:
    name: str
    sources: Sequence[str]
    window: int
    support: float = 0.0
    hot: float = 0.0
    cold: float = 0.0
    ziwei_tail: float = 0.0
    theory_tail: float = 0.0
    meihua_tail: float = 0.0
    max_zone: int | None = None


def metric(values: Sequence[int]) -> Dict[str, Any]:
    return {
        "n": len(values),
        "avg": round(mean(values), 4),
        "min": min(values),
        "max": max(values),
        "ge2": sum(value >= 2 for value in values),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
    }


def source_precision(data: Mapping[str, Any], actuals: Mapping[str, Set[int]], periods: Sequence[str], source: str) -> float:
    total_hits = 0
    total_size = 0
    for period in periods:
        numbers = source_numbers(data, period, source)
        total_hits += hit_count(numbers, actuals[period])
        total_size += len(numbers)
    if total_size <= 0:
        raise ValueError(f"empty source window: {source}")
    return total_hits / total_size


def predict(data: Mapping[str, Any], actuals: Mapping[str, Set[int]], periods: Sequence[str], index: int, config: Config, take: int) -> List[int]:
    period = periods[index]
    train = periods[max(0, index - config.window):index]
    if not train:
        train = periods[:index]
    scores = candidate_scores(data, actuals, train, period, config)
    ranked = [number for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
    return select_balanced(ranked, take, config.max_zone)


def candidate_scores(data: Mapping[str, Any], actuals: Mapping[str, Set[int]], train: Sequence[str], period: str, config: Config) -> Dict[int, float]:
    scores: Dict[int, float] = defaultdict(float)
    counts, omissions = recent_stats(actuals, train[-60:])
    tails = TAIL_CONTEXTS.get(period, {"ziwei": set(), "theory": set(), "meihua": set()})
    for source in config.sources:
        quality = source_precision(data, actuals, train, source) if train else 0.25
        add_source_scores(scores, data, period, source, quality, config.support)
    for number in list(scores):
        scores[number] += config.hot * counts[number] / max(1, len(train[-60:]))
        scores[number] += config.cold * min(omissions[number], 60) / 60
        scores[number] += tail_bonus(number, tails, config)
    return scores


def add_source_scores(scores: Dict[int, float], data: Mapping[str, Any], period: str, source: str, quality: float, support: float) -> None:
    numbers = source_numbers(data, period, source)
    length = len(numbers)
    for offset, number in enumerate(numbers):
        rank_score = (length - offset) / length
        scores[number] += (0.25 + quality * 2.0) * rank_score
        scores[number] += support


def tail_bonus(number: int, tails: Mapping[str, Set[int]], config: Config) -> float:
    tail = number % TAIL_COUNT
    bonus = config.ziwei_tail if tail in tails["ziwei"] else 0.0
    bonus += config.theory_tail if tail in tails["theory"] else 0.0
    bonus += config.meihua_tail if tail in tails["meihua"] else 0.0
    return bonus


def select_balanced(ranked: Sequence[int], take: int, max_zone: int | None) -> List[int]:
    if max_zone is None:
        return list(ranked[:take])
    selected: List[int] = []
    zone_counts: Counter = Counter()
    for number in ranked:
        if zone_counts[zone(number)] >= max_zone:
            continue
        selected.append(number)
        zone_counts[zone(number)] += 1
        if len(selected) == take:
            return selected
    return list(ranked[:take])


def build_configs(kind: str) -> List[Config]:
    sources = PICK_SOURCES if kind == "pick5" else POOL_SOURCES
    take_zone = 3 if kind == "pick5" else 6
    configs: List[Config] = []
    for window in (24, 40, 80, 120):
        configs.extend(config_family(kind, sources, window, take_zone))
    return configs


def config_family(kind: str, sources: Sequence[str], window: int, max_zone: int) -> List[Config]:
    prefix = f"{kind}_w{window}"
    return [
        Config(name=f"{prefix}_source", sources=sources, window=window),
        Config(name=f"{prefix}_support", sources=sources, window=window, support=0.08),
        Config(name=f"{prefix}_hot", sources=sources, window=window, support=0.08, hot=0.35),
        Config(name=f"{prefix}_tails", sources=sources, window=window, support=0.08, ziwei_tail=0.08, theory_tail=0.04, meihua_tail=0.03),
        Config(name=f"{prefix}_balanced", sources=sources, window=window, support=0.08, hot=0.25, max_zone=max_zone),
        Config(name=f"{prefix}_cold_tail", sources=sources, window=window, support=0.05, cold=0.1, ziwei_tail=0.08, theory_tail=0.04),
    ]


def evaluate_configs(data: Mapping[str, Any], actuals: Mapping[str, Set[int]], periods: Sequence[str], configs: Sequence[Config], take: int) -> Dict[str, List[int]]:
    results: Dict[str, List[int]] = {}
    for config in configs:
        values = []
        for index in range(1, len(periods)):
            pick = predict(data, actuals, periods, index, config, take)
            values.append(hit_count(pick, actuals[periods[index]]))
        results[config.name] = values
    return results


def fixed_source_metrics(data: Mapping[str, Any], actuals: Mapping[str, Set[int]], periods: Sequence[str], sources: Sequence[str], take: int) -> Dict[str, Dict[str, Any]]:
    output = {}
    for source in sources:
        values = [hit_count(source_numbers(data, period, source)[:take], actuals[period]) for period in periods[1:]]
        output[source] = metric(values)
    return output


def router_metric(results: Mapping[str, List[int]], lookback: int) -> Dict[str, Any]:
    names = list(results)
    routed = []
    chosen: Counter = Counter()
    for index in range(lookback, len(next(iter(results.values())))):
        best = max(names, key=lambda name: mean(results[name][index - lookback:index]))
        chosen[best] += 1
        routed.append(results[best][index])
    return {"metrics": metric(routed), "chosen": dict(chosen.most_common(8))}


def top_config_metrics(results: Mapping[str, List[int]], limit: int = 8) -> List[Dict[str, Any]]:
    rows = [{"name": name, **metric(values)} for name, values in results.items()]
    return sorted(rows, key=lambda row: (-row["avg"], -row["ge3"], row["name"]))[:limit]


def run(stage2_root: Path) -> Dict[str, Any]:
    data = load_reports(stage2_root)
    actuals = build_actuals()
    pick_periods = aligned_periods(data, PICK_SOURCES)
    pool_periods = aligned_periods(data, POOL_SOURCES)
    set_tail_contexts(pick_periods, pool_periods)
    pick_results = evaluate_configs(data, actuals, pick_periods, build_configs("pick5"), 5)
    pool_results = evaluate_configs(data, actuals, pool_periods, build_configs("pool15"), 15)
    return build_report(data, actuals, pick_periods, pool_periods, pick_results, pool_results)


def set_tail_contexts(pick_periods: Sequence[str], pool_periods: Sequence[str]) -> None:
    global TAIL_CONTEXTS
    all_periods = sorted(set(pick_periods) | set(pool_periods), key=int)
    TAIL_CONTEXTS = build_tail_contexts(all_periods)


def build_report(data: Mapping[str, Any], actuals: Mapping[str, Set[int]], pick_periods: Sequence[str], pool_periods: Sequence[str], pick_results: Mapping[str, List[int]], pool_results: Mapping[str, List[int]]) -> Dict[str, Any]:
    return {
        "scope": {"pick5": [len(pick_periods), pick_periods[0], pick_periods[-1]], "pool15": [len(pool_periods), pool_periods[0], pool_periods[-1]]},
        "fixed_pick_sources": fixed_source_metrics(data, actuals, pick_periods, PICK_SOURCES, 5),
        "fixed_pool_sources": fixed_source_metrics(data, actuals, pool_periods, POOL_SOURCES, 15),
        "top_pick_configs": top_config_metrics(pick_results),
        "top_pool_configs": top_config_metrics(pool_results),
        "pick_router_40": router_metric(pick_results, 40),
        "pool_router_40": router_metric(pool_results, 40),
    }


def write_outputs(report: Mapping[str, Any], output_dir: Path) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "keno8_meta_fusion.json"
    md_path = output_dir / "keno8_meta_fusion.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Meta Fusion Experiment", "", f"- pick5 scope: {report['scope']['pick5']}", f"- pool15 scope: {report['scope']['pool15']}", ""]
    append_table(lines, "Top Pick5 Configs", report["top_pick_configs"])
    append_table(lines, "Top Pool15 Configs", report["top_pool_configs"])
    lines += ["## Routers", "", f"- pick_router_40: {report['pick_router_40']['metrics']}", f"- pool_router_40: {report['pool_router_40']['metrics']}"]
    return "\n".join(lines) + "\n"


def append_table(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| name | avg | ge3 | ge4 | ge5 |", "|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['avg']} | {row['ge3']} | {row['ge4']} | {row['ge5']} |")
    lines.append("")
