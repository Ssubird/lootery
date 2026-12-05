#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Directional neighbor fusion for Keno8 pick5 tickets."""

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
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

import directional_neighbor_report as report_io
import experiment_playtype_profit as profit
import experiment_route_fusion_optimizer as base
from directional_neighbor_evidence import directional_evidence
from meta_fusion_data import build_tail_contexts


OUTPUT_DIR = base.OUTPUT_DIR
REPORT_JSON = OUTPUT_DIR / "keno8_directional_neighbor_fusion.json"
REPORT_MD = OUTPUT_DIR / "keno8_directional_neighbor_fusion.md"
WINDOWS = (12, 40, 100)
DEPTHS = (5, 12)
MODES = {
    "exact": (0,),
    "up": (0, 1, 2),
    "down": (-2, -1, 0),
    "near1": (-1, 0, 1),
    "near2": (-2, -1, 0, 1, 2),
}
TAIL_MODES = ("none", "ziwei", "meihua", "mystic")
SOURCE_SCOPES = ("all", "local", "codex")
OFFSET_PRIOR = {-2: 0.62, -1: 0.86, 0: 1.0, 1: 0.86, 2: 0.62}
TAIL_BOOST = 0.32
LOCAL_BOOSTS = (0.0, 0.35)
DUAL_BONUSES = (0.0, 0.25)


@dataclass(frozen=True)
class PeriodRow:
    period: str
    actual: Set[int]
    sources: Dict[str, List[int]]
    tails: Dict[str, Set[int]]


@dataclass(frozen=True)
class Config:
    window: int
    scope: str
    depth: int
    mode: str
    tail_mode: str
    local_boost: float
    dual_bonus: float

    @property
    def name(self) -> str:
        return f"w{self.window}_{self.scope}_d{self.depth}_{self.mode}_{self.tail_mode}_lb{self.local_boost}_db{self.dual_bonus}"


def unique(values: Iterable[Any]) -> List[int]:
    result: List[int] = []
    for value in values:
        number = int(value)
        if number not in result and 1 <= number <= 80:
            result.append(number)
    return result


def source_family(name: str) -> str:
    if name.startswith("local"):
        return "local"
    if name.startswith("pool"):
        return "pool"
    return "codex"


def source_names(scope: str, sources: Mapping[str, Any]) -> List[str]:
    if scope == "all":
        return list(sources)
    return [name for name in sources if source_family(name) == scope]


def base_weight(name: str) -> float:
    return {"codex": 1.0, "local": 0.78, "pool": 0.54}[source_family(name)]


def rank_weight(index: int, total: int) -> float:
    return (total - index) / total


def load_rows() -> tuple[List[PeriodRow], Dict[str, profit.RankGetter]]:
    data = base.load_data(base.STAGE2_ROOT)
    sources = profit.build_sources()
    periods = base.aligned_periods(data, base.build_sources())
    contexts = build_tail_contexts(periods)
    rows = [period_row(data, sources, contexts, period) for period in periods]
    return rows, sources


def period_row(data: Mapping[str, Any], sources: Mapping[str, profit.RankGetter], contexts: Mapping[str, Any], period: str) -> PeriodRow:
    row = base.period_row(data, period)
    source_rows = {name: unique(getter(row)) for name, getter in sources.items()}
    return PeriodRow(period=period, actual=base.actual_set(data, period), sources=source_rows, tails=tail_sets(contexts.get(period, {})))


def tail_sets(context: Mapping[str, Any]) -> Dict[str, Set[int]]:
    ziwei = set(context.get("ziwei", set()))
    meihua = set(context.get("meihua", set()))
    theory = set(context.get("theory", set()))
    return {"ziwei": ziwei, "meihua": meihua, "mystic": ziwei | meihua | theory}


def build_prefixes(rows: Sequence[PeriodRow], sources: Mapping[str, Any]) -> Dict[tuple[str, int, int], tuple[List[int], List[int]]]:
    prefixes: Dict[tuple[str, int, int], tuple[List[int], List[int]]] = {}
    for name in sources:
        for depth in DEPTHS:
            for offset in (-2, -1, 0, 1, 2):
                prefixes[(name, depth, offset)] = offset_prefix(rows, name, depth, offset)
    return prefixes


def offset_prefix(rows: Sequence[PeriodRow], name: str, depth: int, offset: int) -> tuple[List[int], List[int]]:
    hits = [0]
    totals = [0]
    for row in rows:
        values = shifted(row.sources[name][:depth], offset)
        hits.append(hits[-1] + sum(number in row.actual for number in values))
        totals.append(totals[-1] + len(values))
    return hits, totals


def shifted(numbers: Sequence[int], offset: int) -> List[int]:
    return [number + offset for number in numbers if 1 <= number + offset <= 80]


def offset_weight(prefixes: Mapping[tuple[str, int, int], tuple[List[int], List[int]]], key: tuple[str, int, int], start: int, end: int) -> float:
    hits, totals = prefixes[key]
    hit_count = hits[end] - hits[start]
    total = totals[end] - totals[start]
    if total <= 0:
        raise ValueError(f"empty offset training window: {key}")
    rate = (hit_count + 2.0) / (total + 8.0)
    return max(0.35, min(1.8, rate / 0.25))


def build_configs() -> List[Config]:
    return [
        Config(window, scope, depth, mode, tail, local_boost, dual_bonus)
        for window in WINDOWS
        for scope in SOURCE_SCOPES
        for depth in DEPTHS
        for mode in MODES
        for tail in TAIL_MODES
        for local_boost in LOCAL_BOOSTS
        for dual_bonus in DUAL_BONUSES
    ]


def evaluate_config(rows: Sequence[PeriodRow], sources: Mapping[str, Any], prefixes: Mapping[Any, Any], config: Config) -> Dict[str, Any]:
    values: List[int] = []
    for index in range(config.window, len(rows)):
        ticket = score_ticket(rows[index], sources, prefixes, index - config.window, index, config)
        values.append(len(set(ticket) & rows[index].actual))
    row = profit.payout_row(5, config.name, values)
    row["config"] = config.__dict__
    return row


def score_ticket(row: PeriodRow, sources: Mapping[str, Any], prefixes: Mapping[Any, Any], start: int, end: int, config: Config) -> List[int]:
    scores, support = score_candidates(row, source_names(config.scope, sources), prefixes, start, end, config)
    for number in list(scores):
        scores[number] += refinement(number, support[number], row.tails, config)
    return [number for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:5]]


def score_candidates(row: PeriodRow, names: Sequence[str], prefixes: Mapping[Any, Any], start: int, end: int, config: Config) -> tuple[Dict[int, float], Dict[int, Set[str]]]:
    scores: Dict[int, float] = defaultdict(float)
    support: Dict[int, Set[str]] = defaultdict(set)
    for name in names:
        numbers = row.sources[name][:config.depth]
        for index, number in enumerate(numbers):
            add_offsets(scores, support, name, number, index, len(numbers), prefixes, start, end, config)
    return dict(scores), support


def add_offsets(scores: Dict[int, float], support: Dict[int, Set[str]], name: str, number: int, index: int, total: int, prefixes: Mapping[Any, Any], start: int, end: int, config: Config) -> None:
    for offset in MODES[config.mode]:
        candidate = number + offset
        if not 1 <= candidate <= 80:
            continue
        key = (name, config.depth, offset)
        value = base_weight(name) * rank_weight(index, total) * OFFSET_PRIOR[offset]
        scores[candidate] += value * offset_weight(prefixes, key, start, end)
        support[candidate].add(source_family(name))


def refinement(number: int, families: Set[str], tails: Mapping[str, Set[int]], config: Config) -> float:
    score = 0.0
    if config.tail_mode != "none" and number % 10 in tails[config.tail_mode]:
        score += TAIL_BOOST
    if "local" in families:
        score += config.local_boost
    if len(families) > 1:
        score += config.dual_bonus
    return score


def baseline_rows(rows: Sequence[PeriodRow]) -> List[Dict[str, Any]]:
    targets = ("local_ming_pick", "codex_target20", "codex_single_fused", "codex_single_end2end")
    result = []
    for name in targets:
        values = [len(set(row.sources[name][:5]) & row.actual) for row in rows]
        result.append(profit.payout_row(5, name, values))
    return result


def current_local_ticket(rows: Sequence[PeriodRow], sources: Mapping[str, Any], prefixes: Mapping[Any, Any], config: Config) -> Dict[str, Any]:
    current = current_row()
    local_config = Config(config.window, "local", config.depth, config.mode, config.tail_mode, config.local_boost, config.dual_bonus)
    start = max(0, len(rows) - local_config.window)
    ticket = score_ticket(current, sources, prefixes, start, len(rows), local_config)
    return {"status": "local_only_codex_report_stale", "period": current.period, "config": local_config.name, "ticket": ticket}


def current_row() -> PeriodRow:
    pred = base.read_json(base.PROJECT_ROOT / "reports/mingpan_prediction/keno8_prediction.json")
    play = pred["play_suggestions"]
    sources = {"local_ming_pick": play["pick5"]["numbers"], "local_ming_pool": pred["pool15"], "local_ming_dantuo": play["dantuo"]["dan"] + play["dantuo"]["tuo"]}
    tails = {"ziwei": set(play["tail_context"]["primary_tails"]), "meihua": positive_tails(pred["meihua_analysis"]["tail_scores"])}
    tails["mystic"] = tails["ziwei"] | tails["meihua"] | positive_tails(pred["theory_analysis"]["tail_scores"])
    return PeriodRow(period=str(pred["target"]["period"]), actual=set(), sources=sources, tails=tails)


def positive_tails(scores: Mapping[str, float]) -> Set[int]:
    return {int(tail) for tail, score in scores.items() if float(score) > 0}


def build_report() -> Dict[str, Any]:
    rows, sources = load_rows()
    prefixes = build_prefixes(rows, sources)
    configs = build_configs()
    evaluated = [evaluate_config(rows, sources, prefixes, config) for config in configs]
    top_profit = sorted(evaluated, key=profit_key)[:12]
    top_avg = sorted(evaluated, key=avg_key)[:12]
    return {
        "scope": [len(rows), rows[0].period, rows[-1].period],
        "windows": list(WINDOWS),
        "depths": list(DEPTHS),
        "random_baseline": random_baseline(),
        "directional_evidence_depth5": directional_evidence(rows, sources, 5),
        "directional_evidence_depth12": directional_evidence(rows, sources, 12),
        "baseline_pick5": baseline_rows(rows),
        "top_profit": top_profit,
        "top_avg": top_avg,
        "current": current_local_ticket(rows, sources, prefixes, dict_to_config(top_profit[0]["config"])),
    }


def profit_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return -row["net"], -row["full"], -row["avg_hits"], row["name"]


def avg_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return -row["avg_hits"], -row["full"], -row["net"], row["name"]


def dict_to_config(row: Mapping[str, Any]) -> Config:
    return Config(int(row["window"]), str(row["scope"]), int(row["depth"]), str(row["mode"]), str(row["tail_mode"]), float(row["local_boost"]), float(row["dual_bonus"]))


def random_baseline() -> Dict[str, float]:
    return {"exact": 0.25, "near1": round(random_window_probability((-1, 0, 1)), 4), "near2": round(random_window_probability((-2, -1, 0, 1, 2)), 4)}


def random_window_probability(offsets: Sequence[int]) -> float:
    rates = []
    for number in range(1, 81):
        size = len({number + offset for offset in offsets if 1 <= number + offset <= 80})
        rates.append(1.0 - math.comb(80 - size, 20) / math.comb(80, 20))
    return mean(rates)


def main() -> int:
    report = build_report()
    report_io.write_outputs(report, REPORT_JSON, REPORT_MD)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
