#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Expanded signal fusion for the pure mingpan line."""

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
from dataclasses import asdict, dataclass
from itertools import product
from statistics import mean
from typing import Any, Mapping, Sequence
from pathlib import Path

import experiment_mingpan_line_fusion as ming
import experiment_playtype_profit as profit
from mingpan_dantuo_elbow_core import Structure, evaluate_flags, flags_for, money_metric, notes_for, position_candidates, structures_for_shape


SPLIT = 120
PICK_SIZE = 5
POOL_SIZES = (5, 8, 10, 12, 15)
TOP_NS = (10, 12, 15)
MAX_NOTES = 56
PROFILES = {
    "pool10_best": {"ming": 1.4, "ranked": 0.0, "same20": 0.8, "same8": 0.3, "pool": 0.25, "dt": 0.25, "unique": 0.3},
    "same20_strong": {"ming": 0.8, "ranked": 0.4, "same20": 1.6, "same8": 0.5, "pool": 0.2, "dt": 0.2, "unique": 0.2},
    "balanced": {"ming": 1.0, "ranked": 0.6, "same20": 1.0, "same8": 0.6, "pool": 0.25, "dt": 0.25, "unique": 0.2},
    "same8_pool": {"ming": 0.8, "ranked": 0.4, "same20": 0.8, "same8": 1.0, "pool": 0.3, "dt": 0.2, "unique": 0.2},
}
PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
ELBOW_JSON = OUTPUT_DIR / "keno8_mingpan_dantuo_elbow.json"
HEDGE_JSON = OUTPUT_DIR / "keno8_mingpan_dan_risk_hedge.json"
MODES = {"exact": (0,), "near1": (-1, 0, 1), "near2": (-2, -1, 0, 1, 2), "up": (0, 1, 2), "down": (-2, -1, 0)}
OFFSET_PRIOR = {-2: 0.45, -1: 0.75, 0: 1.0, 1: 0.75, 2: 0.45}


@dataclass(frozen=True)
class ExpandedConfig:
    profile: str
    mode: str
    offset: float
    tail: float
    run: float
    depth: int


def build_report() -> dict[str, Any]:
    points = ming.load_points()
    rows = evaluated_configs(points)
    selected = select_rows(rows)
    dantuo = dantuo_for_config(points, ExpandedConfig(**selected["pool10_selected"]["config"]))
    current = current_block(ExpandedConfig(**selected["pool10_selected"]["config"]), dantuo["selected"])
    return {
        "scope": [len(points), points[0]["period"], points[-1]["period"]],
        "split": {"calibration": SPLIT, "validation": len(points) - SPLIT},
        "signal_notes": signal_notes(),
        "previous_benchmarks": previous_benchmarks(),
        "selected": selected,
        "top_pool10_validation_refs": sorted(rows, key=lambda row: pool_key(row["val"]["10"]), reverse=True)[:8],
        "dantuo_by_cost": dantuo["by_cost"],
        "selected_dantuo": dantuo["selected"],
        "current": current,
    }


def evaluated_configs(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for cfg in config_grid():
        rows.append({"config": asdict(cfg), "cal": pool_metrics(points[:SPLIT], cfg), "val": pool_metrics(points[SPLIT:], cfg)})
    return rows


def config_grid() -> list[ExpandedConfig]:
    return [
        ExpandedConfig(profile, mode, offset, tail, run, depth)
        for profile, mode, offset, tail, run, depth in product(PROFILES, MODES, (0.0, 0.15, 0.35), (0.0, 0.08, 0.18), (0.0, 0.1, 0.25), (5, 8, 12))
    ]


def pool_metrics(points: Sequence[Mapping[str, Any]], cfg: ExpandedConfig) -> dict[str, Any]:
    ranks = [rank_numbers(point["sources"], cfg) for point in points]
    return {str(size): hit_metric([len(set(rank[:size]) & point["actual"]) for point, rank in zip(points, ranks)]) for size in POOL_SIZES}


def select_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    baseline = next(row for row in rows if row["config"] == asdict(ExpandedConfig("pool10_best", "exact", 0.0, 0.0, 0.0, 5)))
    return {
        "baseline": baseline,
        "pool10_selected": max(rows, key=lambda row: pool_key(row["cal"]["10"])),
        "pool10_ge5_selected": max(rows, key=lambda row: ge5_key(row["cal"]["10"])),
        "pool12_selected": max(rows, key=lambda row: pool_key(row["cal"]["12"])),
    }


def rank_numbers(sources: Mapping[str, Sequence[int]], cfg: ExpandedConfig) -> list[int]:
    scores: defaultdict[int, float] = defaultdict(float)
    support: defaultdict[int, set[str]] = defaultdict(set)
    profile = PROFILES[cfg.profile]
    add_base_sources(scores, support, sources, profile)
    add_offset_sources(scores, support, sources, cfg)
    add_tail_consensus(scores, sources, cfg.tail)
    add_run_shape(scores, cfg.run)
    for number in list(scores):
        if support[number] == {"base"}:
            scores[number] += profile["unique"]
    return sorted(range(1, 81), key=lambda number: (-scores[number], number))


def add_base_sources(scores: defaultdict[int, float], support: defaultdict[int, set[str]], sources: Mapping[str, Sequence[int]], profile: Mapping[str, float]) -> None:
    add_rank(scores, support, sources["ming_pick"], profile["ming"], 5, "base")
    add_rank(scores, support, sources["ming_ranked"], profile["ranked"], 15, "base")
    add_rank(scores, support, sources["same20_lift"], profile["same20"], 5, "base")
    add_rank(scores, support, sources["same8_pool"], profile["same8"], 15, "base")
    add_rank(scores, support, sources["ming_pool"], profile["pool"], 15, "base")
    add_rank(scores, support, sources["ming_dt_pool"], profile["dt"], 8, "base")


def add_rank(scores: defaultdict[int, float], support: defaultdict[int, set[str]], values: Sequence[int], weight: float, depth: int, label: str) -> None:
    for index, number in enumerate(values[:depth]):
        scores[int(number)] += weight * (depth - index) / depth
        support[int(number)].add(label)


def add_offset_sources(scores: defaultdict[int, float], support: defaultdict[int, set[str]], sources: Mapping[str, Sequence[int]], cfg: ExpandedConfig) -> None:
    for source, depth in (("ming_ranked", cfg.depth), ("same20_lift", 5), ("same8_pool", cfg.depth)):
        for index, number in enumerate(sources[source][:depth]):
            for offset in MODES[cfg.mode]:
                candidate = int(number) + offset
                if 1 <= candidate <= 80:
                    scores[candidate] += cfg.offset * OFFSET_PRIOR[offset] * (depth - index) / depth
                    support[candidate].add("offset")


def add_tail_consensus(scores: defaultdict[int, float], sources: Mapping[str, Sequence[int]], weight: float) -> None:
    tails = Counter(number % 10 for source in ("ming_pick", "ming_pool", "same20_lift", "same8_pool") for number in sources[source][:15])
    for number in range(1, 81):
        scores[number] += weight * tails[number % 10] / 10


def add_run_shape(scores: defaultdict[int, float], weight: float) -> None:
    if weight <= 0:
        return
    top = set(sorted(range(1, 81), key=lambda number: (-scores[number], number))[:18])
    for start in range(1, 78):
        run = range(start, start + 4)
        count = sum(number in top for number in run)
        if count >= 3:
            for number in run:
                scores[number] += weight * count / 4


def dantuo_for_config(points: Sequence[Mapping[str, Any]], cfg: ExpandedConfig) -> dict[str, Any]:
    ranks = [rank_numbers(point["sources"], cfg) for point in points]
    actuals = [point["actual"] for point in points]
    best: dict[int, dict[str, Any]] = {}
    for top_n in TOP_NS:
        flags = flags_for(ranks, actuals, top_n)
        for struct in structures(top_n, flags[:SPLIT]):
            row = dantuo_row(flags, struct)
            if row["notes"] not in best or dantuo_key(row["cal"]) > dantuo_key(best[row["notes"]]["cal"]):
                best[row["notes"]] = row
    rows = sorted(best.values(), key=lambda row: row["notes"])
    return {"by_cost": rows, "selected": select_dantuo(rows)}


def structures(top_n: int, cal_flags: Sequence[Sequence[bool]]) -> list[Structure]:
    positions = position_candidates(cal_flags)
    rows: list[Structure] = []
    for dan_count in range(0, 3):
        choose = PICK_SIZE - dan_count
        for tuo_count in range(choose, 9):
            if dan_count + tuo_count <= top_n and notes_for(tuo_count, choose) <= MAX_NOTES:
                rows.extend(structures_for_shape(top_n, dan_count, tuo_count, positions))
    return rows


def dantuo_row(flags: Sequence[Sequence[bool]], struct: Structure) -> dict[str, Any]:
    notes = notes_for(struct.tuo_count, PICK_SIZE - struct.dan_count)
    cal_hits, cal_payouts = evaluate_flags(flags[:SPLIT], struct)
    val_hits, val_payouts = evaluate_flags(flags[SPLIT:], struct)
    return {"notes": notes, "cost": notes * profit.NOTE_COST, "structure": asdict(struct), "cal": money_metric(cal_hits, cal_payouts, notes), "val": money_metric(val_hits, val_payouts, notes)}


def select_dantuo(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "cost20": next(row for row in rows if row["notes"] == 10),
        "cost30": next(row for row in rows if row["notes"] == 15),
        "cost40": next(row for row in rows if row["notes"] == 20),
        "cap56": next(row for row in rows if row["notes"] == 56),
    }


def current_block(cfg: ExpandedConfig, selected_dantuo: Mapping[str, Any]) -> dict[str, Any]:
    sources = ming.current_sources()
    ranked = rank_numbers(sources, cfg)
    return {"pool10": ranked[:10], "pool12": ranked[:12], "dantuo": {name: current_pack(ranked, row) for name, row in selected_dantuo.items()}}


def current_pack(ranked: Sequence[int], row: Mapping[str, Any]) -> dict[str, Any]:
    struct = Structure(**row["structure"])
    return {"dan": [ranked[pos - 1] for pos in struct.dan_pos], "tuo": [ranked[pos - 1] for pos in struct.tuo_pos], "notes": row["notes"], "cost": row["cost"], "structure": row["structure"]}


def hit_metric(hits: Sequence[int]) -> dict[str, Any]:
    counts = Counter(hits)
    return {"n": len(hits), "avg": round(mean(hits), 4), "ge3": sum(hit >= 3 for hit in hits), "ge4": sum(hit >= 4 for hit in hits), "ge5": sum(hit >= 5 for hit in hits), "max": max(hits), "exact": dict(sorted(counts.items()))}


def pool_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["avg"], row["ge5"], row["ge4"], row["ge3"]


def ge5_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["ge5"], row["avg"], row["ge4"], row["ge3"]


def dantuo_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["ge5"], row["avg"], row["ge4"], row["roi"]


def signal_notes() -> list[str]:
    return ["offset/neighbor: 对 ming_ranked、same20、same8 做 +-1/+-2 卷积候选", "tail_consensus: 用命盘池、同盘池的尾数共识补权", "run_shape: 对候选中接近4连号的区域补权", "all signals are scored before selecting pool10/pool12/dantuo"]


def previous_benchmarks() -> dict[str, Any]:
    elbow = read_json(ELBOW_JSON)
    hedge = read_json(HEDGE_JSON)
    pool10 = next(row for row in elbow["pool_size_strict"] if row["pool_size"] == 10)
    return {
        "previous_pool10": {"cal": pool10["cal"], "val": pool10["val"]},
        "previous_30_yuan": compact_row(elbow["selected_turnpoints"]["cost_elbow"]),
        "previous_30_yuan_hedge": compact_row(hedge["selected"]["first_ge5_validation"]),
        "previous_cap56": compact_row(elbow["selected_turnpoints"]["high_hit_cap"]),
    }


def compact_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"notes": row["notes"], "cost": row["avg_cost"], "cal": row["cal"], "val": row["val"]}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))
