#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cost sweep for partial pool_cover_2x10 plus local mingpan dantuo."""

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
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Mapping, Sequence

from experiment_route_fusion_optimizer import STAGE2_ROOT, actual_set, aligned_periods, build_sources, load_data, period_row


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
GE4_BONUS = 0.35
GE5_BONUS = 1.4
NOTE_COST = 2
LOCAL_DT_NOTES = 10


@dataclass(frozen=True)
class Config:
    name: str
    window: int
    ge4_bonus: float
    ge5_bonus: float


def patterns() -> List[tuple[int, int, int]]:
    return list(itertools.combinations(range(10), 3))


def cover2_hits(row: Mapping[str, Any], combos: Sequence[tuple[int, int, int]]) -> List[int]:
    cover = row["alloc"]["pool_cover_2x10"]
    actual = actual_set({"alloc": {row["period"]: row["alloc"]}}, row["period"])
    dan = list(cover["dan"])
    tuo = list(cover["tuo"])
    return [len(set(dan + [tuo[a], tuo[b], tuo[c]]) & actual) for a, b, c in combos]


def local_dt_best(row: Mapping[str, Any]) -> int:
    actual = actual_set({"alloc": {row["period"]: row["alloc"]}}, row["period"])
    return max(len(set(ticket) & actual) for ticket in row["ming"]["dantuo"]["tickets"])


def target20_best(row: Mapping[str, Any]) -> int:
    return int(row["alloc"]["recommended_target20"].get("best_direct_n", 0))


def row_with_period(data: Mapping[str, Any], period: str) -> Dict[str, Any]:
    row = period_row(data, period)
    row["period"] = period
    return row


def build_tables(data: Mapping[str, Any], periods: Sequence[str]) -> tuple[List[tuple[int, int, int]], Dict[str, List[int]], Dict[str, int]]:
    combos = patterns()
    hits = {period: cover2_hits(row_with_period(data, period), combos) for period in periods}
    local = {period: local_dt_best(row_with_period(data, period)) for period in periods}
    return combos, hits, local


def pattern_scores(hits: Mapping[str, List[int]], train: Sequence[str], config: Config) -> List[float]:
    scores: List[float] = []
    size = len(next(iter(hits.values())))
    for index in range(size):
        values = [hits[period][index] for period in train]
        scores.append(mean(values) + config.ge4_bonus * rate(values, 4) + config.ge5_bonus * rate(values, 5))
    return scores


def rate(values: Sequence[int], threshold: int) -> float:
    return sum(value >= threshold for value in values) / len(values)


def selected_best(hits: Sequence[int], selected: Sequence[int]) -> int:
    return max(hits[index] for index in selected)


def evaluate_partial(data: Mapping[str, Any], periods: Sequence[str], config: Config, keep: int) -> Dict[str, Any]:
    _, hits, local = build_tables(data, periods)
    partial: List[int] = []
    fused: List[int] = []
    for index in range(config.window, len(periods)):
        train = periods[index - config.window:index]
        scores = pattern_scores(hits, train, config)
        ranked = sorted(range(len(scores)), key=lambda item: -scores[item])
        period = periods[index]
        best = selected_best(hits[period], ranked[:keep])
        partial.append(best)
        fused.append(max(best, local[period]))
    return {
        "cover2_partial": metric(partial, keep),
        "cover2_partial_plus_local_dantuo": metric(fused, keep + LOCAL_DT_NOTES),
    }


def baseline_values(data: Mapping[str, Any], periods: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    values: Dict[str, List[int]] = {"local_dantuo": [], "target20": [], "target20_plus_local_dantuo": [], "cover2x10_full": []}
    costs: Dict[str, List[float]] = {name: [] for name in values}
    for period in periods:
        row = row_with_period(data, period)
        local = local_dt_best(row)
        target = target20_best(row)
        full = int(row["alloc"]["pool_cover_2x10"].get("best_direct_n", 0))
        target_cost = float(row["alloc"]["recommended_target20"].get("cost", 0))
        values["local_dantuo"].append(local)
        values["target20"].append(target)
        values["target20_plus_local_dantuo"].append(max(target, local))
        values["cover2x10_full"].append(full)
        costs["local_dantuo"].append(LOCAL_DT_NOTES * NOTE_COST)
        costs["target20"].append(target_cost)
        costs["target20_plus_local_dantuo"].append(target_cost + LOCAL_DT_NOTES * NOTE_COST)
        costs["cover2x10_full"].append(120 * NOTE_COST)
    return {name: metric_with_cost(values[name], costs[name]) for name in values}


def metric(values: Sequence[int], notes: int) -> Dict[str, Any]:
    return metric_with_cost(values, [notes * NOTE_COST])


def metric_with_cost(values: Sequence[int], costs: Sequence[float]) -> Dict[str, Any]:
    return {
        "n": len(values),
        "avg": round(mean(values), 4),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(value >= 5 for value in values),
        "avg_cost": round(mean(costs), 2),
    }


def build_configs() -> List[Config]:
    return [
        Config("avg_w40", 40, 0.0, 0.0),
        Config("ge4_w40", 40, GE4_BONUS, 0.0),
        Config("burst_w40", 40, GE4_BONUS, GE5_BONUS),
        Config("avg_w80", 80, 0.0, 0.0),
        Config("ge4_w80", 80, GE4_BONUS, 0.0),
        Config("burst_w80", 80, GE4_BONUS, GE5_BONUS),
        Config("avg_w120", 120, 0.0, 0.0),
        Config("ge4_w120", 120, GE4_BONUS, 0.0),
        Config("burst_w120", 120, GE4_BONUS, GE5_BONUS),
    ]


def efficient_frontier(rows: Sequence[Mapping[str, Any]], min_n: int) -> List[Dict[str, Any]]:
    frontier: List[Dict[str, Any]] = []
    costs = sorted({row["cover2_partial_plus_local_dantuo"]["avg_cost"] for row in rows})
    for cost in costs:
        candidates = [row for row in rows if row["cover2_partial_plus_local_dantuo"]["avg_cost"] == cost]
        candidates = [row for row in candidates if row["cover2_partial_plus_local_dantuo"]["n"] >= min_n]
        if not candidates:
            continue
        best = max(candidates, key=lambda row: rank_key(row["cover2_partial_plus_local_dantuo"]))
        item = dict(best["cover2_partial_plus_local_dantuo"])
        frontier.append({"config": best["config"], "keep": best["keep"], **item})
    return frontier


def rank_key(row: Mapping[str, Any]) -> tuple[float, int, int, int]:
    return (float(row["avg"]), int(row["ge5"]), int(row["ge4"]), int(row["n"]))


def selected_patterns(data: Mapping[str, Any], periods: Sequence[str]) -> Dict[str, Any]:
    combos = patterns()
    _, hits, _ = build_tables(data, periods)
    specs = [("cheap30", "avg_w80", 5), ("balanced50", "ge4_w80", 15), ("strong60", "burst_w80", 20)]
    configs = {config.name: config for config in build_configs()}
    output: Dict[str, Any] = {}
    for label, config_name, keep in specs:
        config = configs[config_name]
        train = periods[-config.window:]
        scores = pattern_scores(hits, train, config)
        ranked = sorted(range(len(scores)), key=lambda item: -scores[item])[:keep]
        output[label] = {
            "config": config_name,
            "keep": keep,
            "tuo_position_patterns": [[index + 1 for index in combos[row]] for row in ranked],
        }
    return output


def run() -> Dict[str, Any]:
    data = load_data(STAGE2_ROOT)
    periods = aligned_periods(data, build_sources())
    keeps = [5, 8, 10, 15, 20, 30, 40, 60]
    rows = []
    for config in build_configs():
        for keep in keeps:
            result = evaluate_partial(data, periods, config, keep)
            rows.append({"config": config.name, "keep": keep, **result})
    return {
        "scope": [len(periods), periods[0], periods[-1]],
        "baseline": baseline_values(data, periods),
        "sweep": rows,
        "frontier_n96": efficient_frontier(rows, 96),
        "frontier_n136": efficient_frontier(rows, 136),
        "selected_patterns": selected_patterns(data, periods),
    }


def write_outputs(report: Mapping[str, Any]) -> Dict[str, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "keno8_cover2x10_cost_fusion.json"
    md_path = OUTPUT_DIR / "keno8_cover2x10_cost_fusion.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Cover2x10 Cost Fusion", "", f"- scope: {report['scope']}", ""]
    append_named_table(lines, "Baseline", report["baseline"])
    append_frontier(lines, "Efficient Frontier N>=96", report["frontier_n96"])
    append_frontier(lines, "Efficient Frontier N>=136", report["frontier_n136"])
    append_rows(lines, "Top Partial Cover2x10 + Local Dantuo", top_rows(report["sweep"], "cover2_partial_plus_local_dantuo"))
    append_rows(lines, "Top Partial Cover2x10 Only", top_rows(report["sweep"], "cover2_partial"))
    lines += ["## Selected Tuo Position Patterns", "", json.dumps(report["selected_patterns"], ensure_ascii=False, indent=2)]
    return "\n".join(lines) + "\n"


def top_rows(rows: Sequence[Mapping[str, Any]], key: str) -> List[Mapping[str, Any]]:
    return sorted(rows, key=lambda row: (-row[key]["avg"], row[key]["avg_cost"], -row[key]["ge5"]))[:12]


def append_named_table(lines: List[str], title: str, rows: Mapping[str, Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| plan | n | avg | ge3 | ge4 | ge5 | cost |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        lines.append(f"| {name} | {row['n']} | {row['avg']} | {row['ge3']} | {row['ge4']} | {row['ge5']} | {row['avg_cost']} |")
    lines.append("")


def append_rows(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| config | keep | n | avg | ge3 | ge4 | ge5 | cost |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    key = "cover2_partial_plus_local_dantuo" if "Local" in title else "cover2_partial"
    for row in rows:
        item = row[key]
        lines.append(f"| {row['config']} | {row['keep']} | {item['n']} | {item['avg']} | {item['ge3']} | {item['ge4']} | {item['ge5']} | {item['avg_cost']} |")
    lines.append("")


def append_frontier(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| config | keep | n | avg | ge4 | ge5 | cost |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['config']} | {row['keep']} | {row['n']} | {row['avg']} | {row['ge4']} | {row['ge5']} | {row['avg_cost']} |")
    lines.append("")


def main() -> int:
    paths = write_outputs(run())
    print(f"[OK] wrote {paths['md']}")
    print(f"[OK] wrote {paths['json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
