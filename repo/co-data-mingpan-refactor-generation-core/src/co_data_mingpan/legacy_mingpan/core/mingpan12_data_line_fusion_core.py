#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core search for mingpan12 and data-line fusion."""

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
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

import experiment_mingpan_line_fusion as ming
import experiment_neighborhood_kernel_fusion as kernel
import experiment_playtype_profit as profit
import experiment_route_fusion_optimizer as route
import experiment_main_state_pool_fusion as main_state
import mingpan_expanded_signal_core as expanded
from mingpan_pair_pool10_fusion_core import floor_key, hit_metric, metric_key, old_pool10_config


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
EXPANDED_JSON = OUTPUT_DIR / "keno8_mingpan_expanded_signal_fusion.json"
KERNEL_JSON = OUTPUT_DIR / "keno8_neighborhood_kernel_fusion.json"
MAIN_JSON = OUTPUT_DIR / "keno8_main_state_pool_fusion.json"
SPLIT = 60
POOL_SIZE = 12
DEPTH = 20
NUMBERS = tuple(range(1, 81))
WEIGHTS = (0.0, 0.5, 1.0, 1.5, 2.0)
SUPPORTS = (0.0, 0.2, 0.45)


def build_report() -> dict[str, Any]:
    ming_rows = mingpan_rows()
    data_rows = data_line_rows()
    periods = sorted(set(ming_rows) & set(data_rows), key=int)
    if len(periods) <= SPLIT:
        raise ValueError("not enough common periods for mingpan12 data-line fusion")
    points = [merged_point(period, ming_rows[period], data_rows[period]) for period in periods]
    rows = search_rows(points)
    selected = selected_rows(rows)
    return {
        "scope": [len(points), points[0]["period"], points[-1]["period"]],
        "split": {"calibration": SPLIT, "validation": len(points) - SPLIT},
        "data_line": data_line_note(),
        "baselines": baseline_rows(points),
        "overlap_upper": overlap_rows(points),
        "strict_fusion_selected": selected,
        "validation_reference_top": sorted(rows, key=lambda row: metric_key(row["val"]["pool12"]), reverse=True)[:10],
        "current": current_block(selected),
    }


def mingpan_rows() -> dict[str, dict[str, Any]]:
    points = ming.load_points()
    old_cfg = old_pool10_config()
    exp_cfg = expanded_config()
    rows = {}
    for point in points:
        old_rank = ming.rank_numbers(point["sources"], old_cfg)
        exp_rank = expanded.rank_numbers(point["sources"], exp_cfg)
        pair_rank = pair_ranked(old_rank, exp_rank)
        rows[point["period"]] = {"actual": point["actual"], "ming12": pair_rank, "old": old_rank, "expanded": exp_rank}
    return rows


def expanded_config() -> expanded.ExpandedConfig:
    report = read_json(EXPANDED_JSON)
    return expanded.ExpandedConfig(**report["selected"]["pool10_selected"]["config"])


def pair_ranked(old_rank: Sequence[int], exp_rank: Sequence[int]) -> list[int]:
    scores = defaultdict(float)
    add_rank(scores, old_rank, 1.0)
    add_rank(scores, exp_rank, 1.0)
    for number in set(old_rank[:10]) & set(exp_rank[:10]):
        scores[number] += 0.25
    return sorted(NUMBERS, key=lambda number: (-scores[number], number))


def data_line_rows() -> dict[str, dict[str, Any]]:
    rows = kernel_rows()
    main_rows = main_state_rows()
    for period, row in rows.items():
        if period in main_rows:
            row["main_state10"] = main_rows[period]
    return {period: row for period, row in rows.items() if "main_state10" in row}


def kernel_rows() -> dict[str, dict[str, Any]]:
    cfg = kernel_config()
    data = route.load_data(route.STAGE2_ROOT)
    periods = route.aligned_periods(data, route.build_sources())
    sources = profit.build_sources()
    static = {name: kernel.family_base_weight(kernel.source_family(name)) for name in sources}
    rows = {}
    for index in range(cfg.window, len(periods)):
        train = periods[index - cfg.window:index]
        weights = kernel.learned_source_weights(data, train, sources) if cfg.learned_weights else static
        scores = kernel.score_numbers(route.period_row(data, periods[index]), sources, cfg, weights)
        ranked = sorted(NUMBERS, key=lambda number: (-scores.get(number, 0.0), number))
        rows[periods[index]] = {"kernel10": ranked, "actual": route.actual_set(data, periods[index])}
    return rows


def kernel_config() -> kernel.KernelConfig:
    report = read_json(KERNEL_JSON)
    name = next(row["name"] for row in report["summary"] if row["playtype"] == 10)
    return {cfg.name: cfg for cfg in kernel.build_configs()}[name]


def main_state_rows() -> dict[str, list[int]]:
    state, points, _current = main_state.precompute_pools()
    cfg = main_state.BlendConfig(**read_json(MAIN_JSON)["best_dantuo20"]["config"])
    periods = state.periods[-len(points):]
    return {period: main_state.rank_pool(point, cfg) for period, point in zip(periods, points)}


def merged_point(period: str, ming_row: Mapping[str, Any], data_row: Mapping[str, Any]) -> dict[str, Any]:
    actual = set(ming_row["actual"])
    if actual != set(data_row["actual"]):
        raise ValueError(f"actual mismatch at period {period}")
    return {
        "period": period, "actual": actual, "ming12": ming_row["ming12"],
        "kernel10": data_row["kernel10"], "main_state10": data_row["main_state10"],
    }


def baseline_rows(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        metric_row("ming12_pair", points, "ming12", 12),
        metric_row("kernel10_data", points, "kernel10", 10),
        metric_row("main_state10_data", points, "main_state10", 10),
        metric_row("kernel12_data", points, "kernel10", 12),
        metric_row("main_state12_data", points, "main_state10", 12),
    ]


def metric_row(name: str, points: Sequence[Mapping[str, Any]], key: str, size: int) -> dict[str, Any]:
    ranks = [point[key] for point in points]
    return {"name": name, "size": size, "cal": metric(points[:SPLIT], ranks[:SPLIT], size), "val": metric(points[SPLIT:], ranks[SPLIT:], size)}


def overlap_rows(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [overlap_row(points, "kernel10", 10), overlap_row(points, "main_state10", 10)]


def overlap_row(points: Sequence[Mapping[str, Any]], key: str, size: int) -> dict[str, Any]:
    cal = pair_stats(points[:SPLIT], "ming12", key, size)
    val = pair_stats(points[SPLIT:], "ming12", key, size)
    return {"pair": f"ming12_vs_{key}", "cal": cal, "val": val}


def pair_stats(points: Sequence[Mapping[str, Any]], left: str, right: str, right_size: int) -> dict[str, Any]:
    rows = [period_pair(point, left, right, right_size) for point in points]
    return {
        "avg_overlap": round(mean(row["overlap"] for row in rows), 4),
        "avg_union_size": round(mean(row["union_size"] for row in rows), 4),
        "left": hit_metric([row["left_hit"] for row in rows]),
        "right": hit_metric([row["right_hit"] for row in rows]),
        "union_pool": hit_metric([row["union_hit"] for row in rows]),
        "fixed12_union_oracle": hit_metric([min(12, row["union_hit"]) for row in rows]),
        "left_only": hit_metric([row["left_only"] for row in rows]),
        "right_only": hit_metric([row["right_only"] for row in rows]),
    }


def period_pair(point: Mapping[str, Any], left: str, right: str, right_size: int) -> dict[str, int]:
    actual = point["actual"]
    left_set, right_set = set(point[left][:12]), set(point[right][:right_size])
    union = left_set | right_set
    return {
        "overlap": len(left_set & right_set), "union_size": len(union),
        "left_hit": len(left_set & actual), "right_hit": len(right_set & actual),
        "union_hit": len(union & actual), "left_only": len((left_set - right_set) & actual),
        "right_only": len((right_set - left_set) & actual),
    }


def search_rows(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for mw in WEIGHTS:
        for kw in WEIGHTS:
            for sw in WEIGHTS:
                if mw + kw + sw <= 0:
                    continue
                for support in SUPPORTS:
                    cfg = {"ming": mw, "kernel": kw, "main_state": sw, "support": support}
                    ranks = [fusion_rank(point, cfg) for point in points]
                    rows.append(fusion_row(cfg, points, ranks))
    return rows


def fusion_rank(point: Mapping[str, Any], cfg: Mapping[str, float]) -> list[int]:
    scores = defaultdict(float)
    add_rank(scores, point["ming12"], cfg["ming"])
    add_rank(scores, point["kernel10"], cfg["kernel"])
    add_rank(scores, point["main_state10"], cfg["main_state"])
    for number, count in Counter(point["ming12"][:12] + point["kernel10"][:10] + point["main_state10"][:10]).items():
        scores[number] += cfg["support"] * count
    return sorted(NUMBERS, key=lambda number: (-scores[number], number))


def add_rank(scores: defaultdict[int, float], rank: Sequence[int], weight: float) -> None:
    for index, number in enumerate(rank[:DEPTH]):
        scores[int(number)] += weight * (DEPTH - index) / DEPTH


def fusion_row(cfg: Mapping[str, float], points: Sequence[Mapping[str, Any]], ranks: Sequence[Sequence[int]]) -> dict[str, Any]:
    return {
        "config": dict(cfg),
        "cal": {"pool10": metric(points[:SPLIT], ranks[:SPLIT], 10), "pool12": metric(points[:SPLIT], ranks[:SPLIT], 12)},
        "val": {"pool10": metric(points[SPLIT:], ranks[SPLIT:], 10), "pool12": metric(points[SPLIT:], ranks[SPLIT:], 12)},
    }


def selected_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "pool12_avg": max(rows, key=lambda row: metric_key(row["cal"]["pool12"])),
        "pool12_ge5": max(rows, key=lambda row: ge5_key(row["cal"]["pool12"])),
        "pool12_floor": max(rows, key=lambda row: floor_key(row["cal"]["pool12"])),
        "pool10_avg": max(rows, key=lambda row: metric_key(row["cal"]["pool10"])),
        "pool10_floor": max(rows, key=lambda row: floor_key(row["cal"]["pool10"])),
    }


def current_block(selected: Mapping[str, Any]) -> dict[str, Any]:
    old_rank = ming.rank_numbers(ming.current_sources(), old_pool10_config())
    exp_rank = expanded.rank_numbers(ming.current_sources(), expanded_config())
    current = current_data_ranks()
    point = {"ming12": pair_ranked(old_rank, exp_rank), **current}
    return {name: fusion_rank(point, row["config"])[:12] for name, row in selected.items()} | {"ming12_pair": point["ming12"][:12], **{key: value[:12] for key, value in current.items()}}


def current_data_ranks() -> dict[str, list[int]]:
    state, _points, current = main_state.precompute_pools()
    main_cfg = main_state.BlendConfig(**read_json(MAIN_JSON)["best_dantuo20"]["config"])
    kernel_rank = kernel.current_ticket(kernel_config().name, 10)
    return {"kernel10": fill_rank(kernel_rank), "main_state10": main_state.rank_pool(current, main_cfg)}


def fill_rank(seed: Sequence[int]) -> list[int]:
    result = list(dict.fromkeys(int(number) for number in seed))
    return result + [number for number in NUMBERS if number not in result]


def metric(points: Sequence[Mapping[str, Any]], ranks: Sequence[Sequence[int]], size: int) -> dict[str, Any]:
    return hit_metric([len(set(rank[:size]) & point["actual"]) for point, rank in zip(points, ranks)])


def ge5_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["ge5"], row["avg"], row["ge4"], row["ge3"]


def data_line_note() -> dict[str, Any]:
    return {"kernel_config": kernel_config().name, "main_state_config": read_json(MAIN_JSON)["best_dantuo20"]["config"], "common_scope_reason": "kernel pick10 needs its rolling window, so all methods are compared on the common settled periods only"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))
