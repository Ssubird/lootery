#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Walk-forward route fusion between local mingpan and codex-lottery reports."""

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
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Set


PROJECT_ROOT = Path(__file__).resolve().parents[4]
STAGE2_ROOT = Path("F:/\u684c\u9762/\u7d2b\u5fae\u6597\u6570\u9884\u6d4b/codex-lottery")
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
BASE_HIT_RATE = 0.25
MIN_WEIGHT = 0.05
MAX_WEIGHT = 1.6

@dataclass(frozen=True)
class Source:
    name: str
    family: str
    getter: Callable[[Mapping[str, Any]], List[int]]

@dataclass(frozen=True)
class Config:
    name: str
    window: int
    support_bonus: float
    dual_bonus: float
    zone_limit: int | None = None


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows_by_period(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    return {str(row["period"]): row for row in rows}


def unique(numbers: Iterable[Any]) -> List[int]:
    result: List[int] = []
    seen: Set[int] = set()
    for value in numbers:
        number = int(value)
        if number in seen:
            continue
        seen.add(number)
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


def load_data(stage2_root: Path) -> Dict[str, Any]:
    return {
        "ming": rows_by_period(read_json(PROJECT_ROOT / "reports/mingpan_last180/keno8_validation.json")["rows"]),
        "alloc": rows_by_period(read_json(stage2_root / "reports/report_stage2_ticket_allocator_dual_100.json")["period_rows"]),
        "pool": rows_by_period(read_json(stage2_root / "reports/report_stage2_pool15_mix_100.json")["period_rows"]),
    }


def build_sources() -> List[Source]:
    return [
        Source("local_ming_pick", "local", lambda row: path_numbers(row["ming"], "pick5")),
        Source("local_ming_pool", "local", lambda row: path_numbers(row["ming"], "pool15")),
        Source("local_ming_dantuo", "local", lambda row: joined_numbers(row["ming"], "dantuo")),
        Source("codex_single_cover", "codex", lambda row: path_numbers(row["alloc"], "single_cover_cut", "tickets", "main")),
        Source("codex_single_end2end", "codex", lambda row: path_numbers(row["alloc"], "single_end2end", "tickets", "main")),
        Source("codex_target20", "codex", lambda row: joined_numbers(row["alloc"], "recommended_target20")),
        Source("codex_cover3x9", "codex", lambda row: joined_numbers(row["alloc"], "pool_cover_3x9")),
        Source("codex_cover2x10", "codex", lambda row: joined_numbers(row["alloc"], "pool_cover_2x10")),
        Source("codex_pool_quant", "codex", lambda row: path_numbers(row["pool"], "pool15_quant_mix", "numbers")),
        Source("codex_pool_cold", "codex", lambda row: path_numbers(row["pool"], "cold_skip_pool15", "numbers")),
        Source("codex_pool_super", "codex", lambda row: path_numbers(row["pool"], "pool15_super_mix", "numbers")),
    ]


def aligned_periods(data: Mapping[str, Any], sources: Sequence[Source]) -> List[str]:
    periods = set(data["ming"]) & set(data["alloc"]) & set(data["pool"])
    return [period for period in sorted(periods, key=int) if can_read(data, sources, period)]


def can_read(data: Mapping[str, Any], sources: Sequence[Source], period: str) -> bool:
    try:
        row = period_row(data, period)
        return all(source.getter(row) for source in sources)
    except (KeyError, TypeError):
        return False


def period_row(data: Mapping[str, Any], period: str) -> Dict[str, Mapping[str, Any]]:
    return {"ming": data["ming"][period], "alloc": data["alloc"][period], "pool": data["pool"][period]}


def actual_set(data: Mapping[str, Any], period: str) -> Set[int]:
    row = data["alloc"][period]
    return set(unique(row["actual_numbers"]))


def metric(values: Sequence[int]) -> Dict[str, Any]:
    return {"n": len(values), "avg": round(mean(values), 4), "ge3": sum(value >= 3 for value in values), "ge4": sum(value >= 4 for value in values), "ge5": sum(value >= 5 for value in values), "max": max(values)}


def source_hit_values(data: Mapping[str, Any], periods: Sequence[str], source: Source, take: int) -> List[int]:
    values: List[int] = []
    for period in periods:
        values.append(len(set(source.getter(period_row(data, period))[:take]) & actual_set(data, period)))
    return values


def source_weights(data: Mapping[str, Any], periods: Sequence[str], sources: Sequence[Source]) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    for source in sources:
        hits = 0
        total = 0
        for period in periods:
            numbers = source.getter(period_row(data, period))
            hits += len(set(numbers) & actual_set(data, period))
            total += len(numbers)
        weights[source.name] = smoothed_weight(hits, total)
    return weights


def smoothed_weight(hits: int, total: int) -> float:
    rate = (hits + 2.0) / (total + 8.0)
    log_odds = math.log(rate / (1.0 - rate)) - math.log(BASE_HIT_RATE / (1.0 - BASE_HIT_RATE))
    return max(MIN_WEIGHT, min(MAX_WEIGHT, 0.35 + log_odds))


def candidate_scores(row: Mapping[str, Any], sources: Sequence[Source], weights: Mapping[str, float], config: Config) -> Dict[int, float]:
    scores: Dict[int, float] = defaultdict(float)
    support: Counter[int] = Counter()
    families: Dict[int, Set[str]] = defaultdict(set)
    for source in sources:
        numbers = source.getter(row)
        length = len(numbers)
        for offset, number in enumerate(numbers):
            rank_score = (length - offset) / length
            scores[number] += weights[source.name] * rank_score
            support[number] += 1
            families[number].add(source.family)
    for number in list(scores):
        scores[number] += config.support_bonus * math.log1p(support[number])
        if len(families[number]) > 1:
            scores[number] += config.dual_bonus
    return dict(scores)


def select_numbers(scores: Mapping[int, float], take: int, zone_limit: int | None) -> List[int]:
    ranked = [number for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
    if zone_limit is None:
        return ranked[:take]
    selected: List[int] = []
    zones: Counter[int] = Counter()
    for number in ranked:
        zone_id = (number - 1) // 10
        if zones[zone_id] >= zone_limit:
            continue
        selected.append(number)
        zones[zone_id] += 1
        if len(selected) == take:
            return selected
    return ranked[:take]


def evaluate_config(data: Mapping[str, Any], periods: Sequence[str], sources: Sequence[Source], config: Config, take: int) -> List[int]:
    values: List[int] = []
    for index in range(config.window, len(periods)):
        train = periods[index - config.window:index]
        weights = source_weights(data, train, sources)
        row = period_row(data, periods[index])
        scores = candidate_scores(row, sources, weights, config)
        pick = select_numbers(scores, take, config.zone_limit)
        values.append(len(set(pick) & actual_set(data, periods[index])))
    return values


def dantuo_best_hit(pool: Sequence[int], actual: Set[int], dan_count: int, tuo_count: int) -> int:
    dan = list(pool[:dan_count])
    tuo = list(pool[dan_count:dan_count + tuo_count])
    best = 0
    for combo in itertools.combinations(tuo, 5 - dan_count):
        best = max(best, len(set(dan + list(combo)) & actual))
    return best


def evaluate_dantuo(data: Mapping[str, Any], periods: Sequence[str], sources: Sequence[Source], config: Config) -> List[int]:
    values: List[int] = []
    for index in range(config.window, len(periods)):
        train = periods[index - config.window:index]
        weights = source_weights(data, train, sources)
        scores = candidate_scores(period_row(data, periods[index]), sources, weights, config)
        pool = select_numbers(scores, 8, config.zone_limit)
        values.append(dantuo_best_hit(pool, actual_set(data, periods[index]), 3, 5))
    return values


def build_configs() -> List[Config]:
    configs: List[Config] = []
    for window in (24, 40, 80, 120):
        for support in (0.0, 0.05, 0.12, 0.2):
            for dual in (0.0, 0.08, 0.16, 0.3):
                base = f"w{window}_s{support}_d{dual}"
                configs += [Config(f"bayes_{base}", window, support, dual), Config(f"bayes_zone_{base}", window, support, dual, 2)]
    return configs


def top_rows(results: Mapping[str, List[int]], limit: int) -> List[Dict[str, Any]]:
    rows = [{"name": name, **metric(values)} for name, values in results.items()]
    return sorted(rows, key=lambda row: (-row["avg"], -row["ge4"], -row["ge5"], row["name"]))[:limit]


def complement_summary(data: Mapping[str, Any], periods: Sequence[str], sources: Sequence[Source]) -> Dict[str, Any]:
    head_sources = [source for source in sources if "pool" not in source.name and "cover" not in source.name]
    best_values: List[int] = []
    union_values: List[int] = []
    for period in periods:
        row = period_row(data, period)
        actual = actual_set(data, period)
        tickets = [source.getter(row)[:5] for source in head_sources]
        best_values.append(max(len(set(ticket) & actual) for ticket in tickets))
        union_values.append(len(set().union(*map(set, tickets)) & actual))
    return {"best_head5_oracle": metric(best_values), "head5_union": metric(union_values)}


def run(stage2_root: Path) -> Dict[str, Any]:
    data = load_data(stage2_root)
    sources = build_sources()
    periods = aligned_periods(data, sources)
    configs = build_configs()
    pick_results = {config.name: evaluate_config(data, periods, sources, config, 5) for config in configs}
    pool_results = {config.name: evaluate_config(data, periods, sources, config, 15) for config in configs}
    dantuo_results = {config.name: evaluate_dantuo(data, periods, sources, config) for config in configs}
    return build_report(data, periods, sources, pick_results, pool_results, dantuo_results)


def build_report(data: Mapping[str, Any], periods: Sequence[str], sources: Sequence[Source], pick: Mapping[str, List[int]], pool: Mapping[str, List[int]], dantuo: Mapping[str, List[int]]) -> Dict[str, Any]:
    return {
        "scope": [len(periods), periods[0], periods[-1]],
        "fixed_sources": {source.name: metric(source_hit_values(data, periods, source, 5)) for source in sources},
        "complement": complement_summary(data, periods, sources),
        "top_pick5": top_rows(pick, 8),
        "top_pool15": top_rows(pool, 8),
        "top_dantuo_3x5": top_rows(dantuo, 8),
    }


def write_outputs(report: Mapping[str, Any]) -> Dict[str, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "keno8_route_fusion_optimizer.json"
    md_path = OUTPUT_DIR / "keno8_route_fusion_optimizer.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Route Fusion Optimizer", "", f"- scope: {report['scope']}", ""]
    fixed = [{"name": name, **row} for name, row in report["fixed_sources"].items()]
    append_table(lines, "Fixed Source Head5", sorted(fixed, key=lambda row: (-row["avg"], row["name"])))
    lines += ["## Complement Upper Bound", "", f"- best_head5_oracle: {report['complement']['best_head5_oracle']}", f"- head5_union: {report['complement']['head5_union']}", ""]
    append_table(lines, "Top Bayesian Pick5", report["top_pick5"])
    append_table(lines, "Top Bayesian Pool15", report["top_pool15"])
    append_table(lines, "Top Bayesian Dantuo 3x5", report["top_dantuo_3x5"])
    return "\n".join(lines) + "\n"


def append_table(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| name | avg | ge3 | ge4 | ge5 | max |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['avg']} | {row['ge3']} | {row['ge4']} | {row['ge5']} | {row['max']} |")
    lines.append("")


def main() -> int:
    paths = write_outputs(run(STAGE2_ROOT))
    print(f"[OK] wrote {paths['md']}")
    print(f"[OK] wrote {paths['json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
