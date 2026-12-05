#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core logic for mingpan pool10 pair fusion."""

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
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

import experiment_mingpan_line_fusion as ming
import mingpan_expanded_signal_core as expanded


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
ELBOW_JSON = OUTPUT_DIR / "keno8_mingpan_dantuo_elbow.json"
SPLIT = 120
POOL_SIZE = 10
RANK_MAX = 80
TOP_EXPANDED = 12
NEW_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
OVERLAP_BONUSES = (-0.15, 0.0, 0.15, 0.3)
DIVERSITY_BONUSES = (0.0, 0.08, 0.16)


def build_report() -> dict[str, Any]:
    points = ming.load_points()
    old_cfg = old_pool10_config()
    old_ranks = [ming.rank_numbers(point["sources"], old_cfg) for point in points]
    expanded_set = expanded_candidates(points)
    selected_exp = next(row for row in expanded_set if row["name"] == "pool10_selected")
    rows = fusion_rows(points, old_ranks, expanded_set)
    selected = selected_rows(rows)
    return {
        "scope": [len(points), points[0]["period"], points[-1]["period"]],
        "split": {"calibration": SPLIT, "validation": len(points) - SPLIT},
        "metric_note": "ge5 means hit >= 5 for pool10 metrics, so 6+ hits are included.",
        "baseline": baseline_block(points, old_cfg, old_ranks, expanded_set),
        "pair_overlap": pair_report(points, old_ranks, selected_exp["ranks"]),
        "strict_fusion_selected": selected,
        "validation_reference_top": sorted(rows, key=lambda row: metric_key(row["val"]), reverse=True)[:10],
        "current": current_block(old_cfg, selected_exp, selected),
    }


def old_pool10_config() -> ming.Config:
    elbow = read_json(ELBOW_JSON)
    row = next(item for item in elbow["pool_size_strict"] if item["pool_size"] == POOL_SIZE)
    return ming.Config(**row["config"])


def expanded_candidates(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = expanded.evaluated_configs(points)
    result = []
    for row in unique_configs(selected_expanded_rows(rows)):
        cfg = expanded.ExpandedConfig(**row["config"])
        ranks = [expanded.rank_numbers(point["sources"], cfg) for point in points]
        result.append({"name": row["name"], "config": row["config"], "ranks": ranks})
    return result


def selected_expanded_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    selected = expanded.select_rows(rows)
    result = [{"name": name, "config": row["config"]} for name, row in selected.items()]
    for name, key in (("cal_avg_top", metric_key), ("cal_ge5_top", ge5_key)):
        top = sorted(rows, key=lambda row: key(row["cal"]["10"]), reverse=True)[:TOP_EXPANDED]
        result.extend({"name": f"{name}_{idx}", "config": row["config"]} for idx, row in enumerate(top, 1))
    return result


def baseline_block(points: Sequence[Mapping[str, Any]], old_cfg: ming.Config, old_ranks: Sequence[Sequence[int]], expanded_set: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = [{"name": "old_avg_pool10", "config": asdict(old_cfg), "cal": metric_for(points[:SPLIT], old_ranks[:SPLIT]), "val": metric_for(points[SPLIT:], old_ranks[SPLIT:])}]
    for row in expanded_set[:4]:
        rows.append({"name": row["name"], "config": row["config"], "cal": metric_for(points[:SPLIT], row["ranks"][:SPLIT]), "val": metric_for(points[SPLIT:], row["ranks"][SPLIT:])})
    return rows


def pair_report(points: Sequence[Mapping[str, Any]], old_ranks: Sequence[Sequence[int]], new_ranks: Sequence[Sequence[int]]) -> dict[str, Any]:
    return {
        "old_vs_expanded_pool10_selected": {
            "cal": pair_stats(points[:SPLIT], old_ranks[:SPLIT], new_ranks[:SPLIT]),
            "val": pair_stats(points[SPLIT:], old_ranks[SPLIT:], new_ranks[SPLIT:]),
        }
    }


def pair_stats(points: Sequence[Mapping[str, Any]], old_ranks: Sequence[Sequence[int]], new_ranks: Sequence[Sequence[int]]) -> dict[str, Any]:
    rows = [period_pair(point, old, new) for point, old, new in zip(points, old_ranks, new_ranks)]
    return {
        "avg_overlap": round(mean(row["overlap"] for row in rows), 4),
        "avg_union_size": round(mean(row["union_size"] for row in rows), 4),
        "old": hit_metric([row["old_hit"] for row in rows]),
        "expanded": hit_metric([row["new_hit"] for row in rows]),
        "union_pool": hit_metric([row["union_hit"] for row in rows]),
        "best_of_two_oracle": hit_metric([row["best_two"] for row in rows]),
        "fixed10_from_union_oracle": hit_metric([row["fixed10_oracle"] for row in rows]),
        "old_only_hits": hit_metric([row["old_only_hit"] for row in rows]),
        "expanded_only_hits": hit_metric([row["new_only_hit"] for row in rows]),
        "overlap_size_exact": dict(sorted(Counter(row["overlap"] for row in rows).items())),
    }


def period_pair(point: Mapping[str, Any], old_rank: Sequence[int], new_rank: Sequence[int]) -> dict[str, int]:
    actual = point["actual"]
    old, new = set(old_rank[:POOL_SIZE]), set(new_rank[:POOL_SIZE])
    union, both = old | new, old & new
    union_hit = len(union & actual)
    return {
        "overlap": len(both), "union_size": len(union), "old_hit": len(old & actual),
        "new_hit": len(new & actual), "union_hit": union_hit,
        "best_two": max(len(old & actual), len(new & actual)),
        "fixed10_oracle": min(POOL_SIZE, union_hit),
        "old_only_hit": len((old - new) & actual), "new_only_hit": len((new - old) & actual),
    }


def fusion_rows(points: Sequence[Mapping[str, Any]], old_ranks: Sequence[Sequence[int]], expanded_set: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for expanded_row in expanded_set:
        rows.extend(weighted_rows(points, old_ranks, expanded_row))
        rows.extend(quota_rows(points, old_ranks, expanded_row))
    return rows


def weighted_rows(points: Sequence[Mapping[str, Any]], old_ranks: Sequence[Sequence[int]], expanded_row: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for new_weight in NEW_WEIGHTS:
        for overlap in OVERLAP_BONUSES:
            for diversity in DIVERSITY_BONUSES:
                params = {"new_weight": new_weight, "overlap": overlap, "diversity": diversity}
                ranks = [weighted_pick(old, new, params) for old, new in zip(old_ranks, expanded_row["ranks"])]
                rows.append(fusion_row("weighted", expanded_row, params, points, ranks))
    return rows


def quota_rows(points: Sequence[Mapping[str, Any]], old_ranks: Sequence[Sequence[int]], expanded_row: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for old_take in range(POOL_SIZE + 1):
        params = {"old_take": old_take, "new_take": POOL_SIZE - old_take}
        ranks = [quota_pick(old, new, old_take) for old, new in zip(old_ranks, expanded_row["ranks"])]
        rows.append(fusion_row("quota", expanded_row, params, points, ranks))
    return rows


def fusion_row(kind: str, expanded_row: Mapping[str, Any], params: Mapping[str, Any], points: Sequence[Mapping[str, Any]], ranks: Sequence[Sequence[int]]) -> dict[str, Any]:
    return {
        "kind": kind, "expanded_source": expanded_row["name"], "expanded_config": expanded_row["config"],
        "params": dict(params), "cal": metric_for(points[:SPLIT], ranks[:SPLIT]),
        "val": metric_for(points[SPLIT:], ranks[SPLIT:]),
    }


def weighted_pick(old_rank: Sequence[int], new_rank: Sequence[int], params: Mapping[str, float]) -> list[int]:
    old_pos, new_pos = position_map(old_rank), position_map(new_rank)
    old_top, new_top = set(old_rank[:POOL_SIZE]), set(new_rank[:POOL_SIZE])
    scores = {}
    for number in range(1, RANK_MAX + 1):
        score = rank_score(old_pos[number]) + params["new_weight"] * rank_score(new_pos[number])
        score += bonus(number, old_top, new_top, params)
        scores[number] = score
    return sorted(scores, key=lambda number: (-scores[number], number))[:POOL_SIZE]


def bonus(number: int, old_top: set[int], new_top: set[int], params: Mapping[str, float]) -> float:
    if number in old_top and number in new_top:
        return params["overlap"]
    if number in old_top or number in new_top:
        return params["diversity"]
    return 0.0


def quota_pick(old_rank: Sequence[int], new_rank: Sequence[int], old_take: int) -> list[int]:
    seed = list(old_rank[:old_take]) + list(new_rank[: POOL_SIZE - old_take])
    result = unique(seed)
    for number in weighted_pick(old_rank, new_rank, {"new_weight": 1.0, "overlap": 0.0, "diversity": 0.0}):
        if number not in result:
            result.append(number)
        if len(result) == POOL_SIZE:
            return result
    raise ValueError("cannot fill pool10")


def current_block(old_cfg: ming.Config, selected_exp: Mapping[str, Any], selected: Mapping[str, Any]) -> dict[str, Any]:
    sources = ming.current_sources()
    old_rank = ming.rank_numbers(sources, old_cfg)
    new_rank = expanded.rank_numbers(sources, expanded.ExpandedConfig(**selected_exp["config"]))
    return {
        "old_pool10": old_rank[:POOL_SIZE], "expanded_pool10": new_rank[:POOL_SIZE],
        "strict_avg_fusion": current_pick(old_rank, new_rank, selected["avg_selected"]),
        "strict_ge5_fusion": current_pick(old_rank, new_rank, selected["ge5_selected"]),
        "strict_floor_fusion": current_pick(old_rank, new_rank, selected["floor_selected"]),
        "strict_balanced_fusion": current_pick(old_rank, new_rank, selected["balanced_selected"]),
    }


def current_pick(old_rank: Sequence[int], new_rank: Sequence[int], row: Mapping[str, Any]) -> list[int]:
    if row["kind"] == "quota":
        return quota_pick(old_rank, new_rank, int(row["params"]["old_take"]))
    return weighted_pick(old_rank, new_rank, row["params"])


def selected_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "avg_selected": max(rows, key=lambda row: metric_key(row["cal"])),
        "ge5_selected": max(rows, key=lambda row: ge5_key(row["cal"])),
        "floor_selected": max(rows, key=lambda row: floor_key(row["cal"])),
        "balanced_selected": max(rows, key=lambda row: balanced_score(row["cal"])),
    }


def metric_for(points: Sequence[Mapping[str, Any]], ranks: Sequence[Sequence[int]]) -> dict[str, Any]:
    hits = [len(set(rank[:POOL_SIZE]) & point["actual"]) for point, rank in zip(points, ranks)]
    return hit_metric(hits)


def hit_metric(hits: Sequence[int]) -> dict[str, Any]:
    counts = Counter(hits)
    zero = counts.get(0, 0)
    n = len(hits)
    return {
        "n": n,
        "avg": round(mean(hits), 4),
        "ge3": sum(hit >= 3 for hit in hits),
        "ge4": sum(hit >= 4 for hit in hits),
        "ge5": sum(hit >= 5 for hit in hits),
        "zero": zero,
        "min": min(hits),
        "max": max(hits),
        "hit_rate": round((n - zero) / n, 4),
        "all_hit": zero == 0,
        "exact": dict(sorted(counts.items())),
    }


def metric_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["avg"], row["ge5"], row["ge4"], row["ge3"]


def ge5_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["ge5"], row["avg"], row["ge4"], row["ge3"]


def floor_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return (
        int(row["all_hit"]),
        -row["zero"],
        row["min"],
        row["hit_rate"],
        row["avg"],
        row["ge5"],
        row["ge4"],
        row["ge3"],
    )


def balanced_score(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["avg"] + row["ge5"] / row["n"] * 0.8 + row["ge4"] / row["n"] * 0.2, row["avg"]


def position_map(rank: Sequence[int]) -> dict[int, int]:
    return {number: index + 1 for index, number in enumerate(rank)}


def rank_score(position: int) -> float:
    return (RANK_MAX + 1 - position) / RANK_MAX


def unique(values: Sequence[int]) -> list[int]:
    result = []
    for value in values:
        if value not in result:
            result.append(int(value))
    return result


def unique_configs(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result, seen = [], set()
    for row in rows:
        key = tuple(sorted(row["config"].items()))
        if key not in seen:
            seen.add(key)
            result.append(dict(row))
    return result


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))
