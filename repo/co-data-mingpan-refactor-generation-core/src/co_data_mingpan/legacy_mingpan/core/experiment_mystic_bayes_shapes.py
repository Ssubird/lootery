#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Walk-forward test for Ziwei-derived Bayesian shape and element cues."""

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


import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set

import meta_fusion_runner as fusion
from meta_fusion_data import (
    PICK_SOURCES,
    PROJECT_ROOT,
    aligned_periods,
    build_actuals,
    build_tail_contexts,
    hit_count,
    load_reports,
    load_stage2_root,
)
from mingpan_data_utils import TAIL_COUNT, zone
from mystic_bayes_context import MysticContext, build_contexts


OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
TAKE = 5
RUN_SEARCH_LIMIT = 40
TAIL_PRESSURE_CAP = 4


@dataclass(frozen=True, kw_only=True)
class MysticConfig:
    name: str
    base: fusion.Config
    element_weight: float = 0.0
    run_weight: float = 0.0
    cluster_weight: float = 0.0
    tail_pack: bool = False


def build_configs() -> List[MysticConfig]:
    configs = []
    for window in (24, 40, 80, 120):
        configs.extend(config_family(tail_base(window)))
        configs.extend(config_family(hot_base(window)))
    return configs


def tail_base(window: int) -> fusion.Config:
    return fusion.Config(
        name=f"tail_w{window}",
        sources=PICK_SOURCES,
        window=window,
        support=0.08,
        ziwei_tail=0.08,
        theory_tail=0.04,
        meihua_tail=0.03,
    )


def hot_base(window: int) -> fusion.Config:
    return fusion.Config(
        name=f"hot_w{window}",
        sources=PICK_SOURCES,
        window=window,
        support=0.08,
        hot=0.35,
    )


def config_family(base: fusion.Config) -> List[MysticConfig]:
    prefix = f"mystic_{base.name}"
    return [
        MysticConfig(name=f"{prefix}_tail_score", base=base, element_weight=0.5),
        MysticConfig(name=f"{prefix}_tail_pack", base=base, element_weight=0.3, tail_pack=True),
        MysticConfig(name=f"{prefix}_run4", base=base, run_weight=0.35),
        MysticConfig(name=f"{prefix}_cluster", base=base, cluster_weight=0.25),
        MysticConfig(name=f"{prefix}_all", base=base, element_weight=0.35, run_weight=0.25, cluster_weight=0.15, tail_pack=True),
    ]


def predict(
    data: Mapping[str, Any],
    actuals: Mapping[str, Set[int]],
    periods: Sequence[str],
    contexts: Mapping[str, MysticContext],
    index: int,
    config: MysticConfig,
) -> List[int]:
    period = periods[index]
    train = periods[max(0, index - config.base.window):index]
    scores = fusion.candidate_scores(data, actuals, train, period, config.base)
    apply_mystic_scores(scores, contexts[period], config)
    return select_mystic(scores, contexts[period], config)


def apply_mystic_scores(scores: Dict[int, float], context: MysticContext, config: MysticConfig) -> None:
    run_score = context.shape_scores["run.ge4"] + context.shape_scores["run.ge5"]
    cluster_score = context.shape_scores["same_tail.ge5"] + context.shape_scores["same_tail.ge6"]
    for number in list(scores):
        scores[number] += config.element_weight * context.element_tail_scores[number % TAIL_COUNT]
        scores[number] += config.run_weight * run_score * run_pressure(number, scores)
        scores[number] += config.cluster_weight * cluster_score * tail_pressure(number, scores)


def run_pressure(number: int, scores: Mapping[int, float]) -> float:
    for start in range(number - 3, number + 1):
        if all(start + offset in scores for offset in range(4)):
            return 1.0
    return 0.0


def tail_pressure(number: int, scores: Mapping[int, float]) -> float:
    tail = number % TAIL_COUNT
    count = sum(1 for candidate in scores if candidate % TAIL_COUNT == tail)
    return min(count, TAIL_PRESSURE_CAP) / TAIL_PRESSURE_CAP


def select_mystic(scores: Mapping[int, float], context: MysticContext, config: MysticConfig) -> List[int]:
    ranked = [number for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
    selected = seed_run4(ranked, scores, context, config)
    if not selected:
        selected = seed_tail_pack(ranked, context, config)
    fill_selected(selected, ranked, config.base.max_zone)
    return selected[:TAKE]


def seed_run4(
    ranked: Sequence[int],
    scores: Mapping[int, float],
    context: MysticContext,
    config: MysticConfig,
) -> List[int]:
    if config.run_weight <= 0 or context.shape_scores["run.ge4"] <= 0:
        return []
    ranked_set = set(ranked[:RUN_SEARCH_LIMIT])
    runs = [tuple(range(number, number + 4)) for number in ranked_set if is_run_start(number, ranked_set)]
    if not runs:
        return []
    return list(max(runs, key=lambda run: sum(scores[number] for number in run)))


def is_run_start(number: int, candidates: Set[int]) -> bool:
    return all(number + offset in candidates for offset in range(4))


def seed_tail_pack(ranked: Sequence[int], context: MysticContext, config: MysticConfig) -> List[int]:
    if not config.tail_pack:
        return []
    best_tail, best_score = max(context.element_tail_scores.items(), key=lambda item: item[1])
    if best_score <= 0:
        return []
    numbers = [number for number in ranked if number % TAIL_COUNT == best_tail]
    return numbers[:TAKE] if len(numbers) >= TAKE else []


def fill_selected(selected: List[int], ranked: Sequence[int], max_zone: int | None) -> None:
    zone_counts = Counter(zone(number) for number in selected)
    for number in ranked:
        if number in selected:
            continue
        if max_zone is not None and zone_counts[zone(number)] >= max_zone:
            continue
        selected.append(number)
        zone_counts[zone(number)] += 1
        if len(selected) == TAKE:
            return


def evaluate(data: Mapping[str, Any], actuals: Mapping[str, Set[int]], periods: Sequence[str]) -> Dict[str, Any]:
    contexts = build_contexts(periods)
    fusion.TAIL_CONTEXTS = build_tail_contexts(periods)
    results = {}
    for config in build_configs():
        hits = evaluate_config(data, actuals, periods, contexts, config)
        results[config.name] = fusion.metric(hits)
    return build_report(periods, contexts, results)


def evaluate_config(
    data: Mapping[str, Any],
    actuals: Mapping[str, Set[int]],
    periods: Sequence[str],
    contexts: Mapping[str, MysticContext],
    config: MysticConfig,
) -> List[int]:
    hits = []
    for index in range(1, len(periods)):
        pick = predict(data, actuals, periods, contexts, index, config)
        hits.append(hit_count(pick, actuals[periods[index]]))
    return hits


def build_report(periods: Sequence[str], contexts: Mapping[str, MysticContext], results: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "scope": [len(periods), periods[0], periods[-1]],
        "definitions": {
            "run.ge4": "actual draw contains n,n+1,n+2,n+3",
            "tail": "a focused tail is counted only when it appears at least 5 times",
        },
        "top_configs": top_rows(results),
        "all_configs": all_rows(results),
        "cue_summary": cue_summary(contexts),
    }


def top_rows(results: Mapping[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return all_rows(results)[:10]


def all_rows(results: Mapping[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = [{"name": name, **metrics} for name, metrics in results.items()]
    return sorted(rows, key=lambda row: (-row["avg"], -row["ge3"], row["name"]))


def cue_summary(contexts: Mapping[str, MysticContext]) -> Dict[str, Any]:
    shape_active = Counter()
    tail_active = Counter()
    for context in contexts.values():
        shape_active.update(key for key, value in context.shape_scores.items() if value > 0)
        tail_active.update(str(key) for key, value in context.element_tail_scores.items() if value > 0)
    return {"shape_active": dict(shape_active.most_common()), "tail_active": dict(tail_active.most_common())}


def write_outputs(report: Mapping[str, Any]) -> Dict[str, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "keno8_mystic_bayes_shapes.json"
    md_path = OUTPUT_DIR / "keno8_mystic_bayes_shapes.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Mystic Bayes Shape Experiment", "", f"- scope: {report['scope']}", ""]
    lines += ["## Definitions", "", f"- run.ge4: {report['definitions']['run.ge4']}", f"- tail: {report['definitions']['tail']}", ""]
    lines += ["## Top Configs", "", "| name | avg | ge2 | ge3 | ge4 | ge5 |", "|---|---:|---:|---:|---:|---:|"]
    for row in report["top_configs"]:
        lines.append(f"| {row['name']} | {row['avg']} | {row['ge2']} | {row['ge3']} | {row['ge4']} | {row['ge5']} |")
    lines += ["", "## Cue Summary", "", f"- shape_active: {report['cue_summary']['shape_active']}", f"- tail_active: {report['cue_summary']['tail_active']}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2-root")
    args = parser.parse_args()
    data = load_reports(load_stage2_root(args.stage2_root))
    actuals = build_actuals()
    periods = aligned_periods(data, PICK_SOURCES)
    outputs = write_outputs(evaluate(data, actuals, periods))
    print(json.dumps({key: str(value) for key, value in outputs.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
