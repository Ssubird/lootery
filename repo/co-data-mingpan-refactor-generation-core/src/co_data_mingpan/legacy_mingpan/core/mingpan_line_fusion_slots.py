#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Slot-template search for the mingpan line fusion report."""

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
from collections import Counter
from statistics import mean, pstdev
from typing import Any, Mapping, Sequence

import experiment_playtype_profit as profit


PICK_SIZE = 5
SPLIT = 120
CANDIDATE_LIMIT = 28
MIN_CAL_AVG = 1.45
SOURCE_DEPTHS = {
    "ming_pick": 5,
    "ming_ranked": 15,
    "ming_pool": 15,
    "ming_dt_pool": 8,
    "same20_lift": 5,
    "same8_pool": 15,
}
FALLBACK_ORDER = ("ming_pick", "ming_ranked", "same20_lift", "same8_pool", "ming_pool", "ming_dt_pool")


def search_slot_templates(points: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cal = points[:SPLIT]
    val = points[SPLIT:]
    candidates = top_slot_candidates(cal)
    rows = [template_row(points, slots) for slots in itertools.combinations(candidates, PICK_SIZE)]
    rows = [row for row in rows if row["cal"]["avg"] >= MIN_CAL_AVG]
    baseline = baseline_row(cal, val)
    no_drop_rows = [row for row in rows if no_drop(row, baseline)]
    if not no_drop_rows:
        raise ValueError("no slot template can match the ming_pick validation baseline")
    return {
        "candidate_count": len(candidates),
        "searched_templates": len(rows),
        "no_drop_templates": len(no_drop_rows),
        "baseline_ming_pick": baseline,
        "no_drop_template": max(no_drop_rows, key=robust_key),
        "robust_template": max(rows, key=robust_key),
        "cal_avg_template": max(rows, key=cal_avg_key),
        "validation_upper_template": max(rows, key=validation_key),
    }


def top_slot_candidates(points: Sequence[Mapping[str, Any]]) -> list[tuple[str, int]]:
    scored = []
    for source, depth in SOURCE_DEPTHS.items():
        for position in range(1, depth + 1):
            slot = (source, position)
            hits = sum(slot_value(point, slot) in point["actual"] for point in points)
            scored.append((hits / len(points), slot))
    return [slot for _, slot in sorted(scored, reverse=True)[:CANDIDATE_LIMIT]]


def template_row(points: Sequence[Mapping[str, Any]], slots: Sequence[tuple[str, int]]) -> dict[str, Any]:
    cal = points[:SPLIT]
    val = points[SPLIT:]
    segments = [points[:60], points[60:SPLIT], points[90:SPLIT]]
    segment_metrics = [hit_metric(template_hits(segment, slots)) for segment in segments]
    row = {
        "slots": [list(slot) for slot in slots],
        "cal": hit_metric(template_hits(cal, slots)),
        "val": hit_metric(template_hits(val, slots)),
        "cal_segments": segment_metrics,
    }
    row["robust_score"] = round(robust_score(row), 4)
    return row


def baseline_row(cal: Sequence[Mapping[str, Any]], val: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"cal": hit_metric(source_hits(cal, "ming_pick")), "val": hit_metric(source_hits(val, "ming_pick"))}


def template_hits(points: Sequence[Mapping[str, Any]], slots: Sequence[tuple[str, int]]) -> list[int]:
    return [len(set(slot_ticket(point["sources"], slots)) & point["actual"]) for point in points]


def source_hits(points: Sequence[Mapping[str, Any]], source: str) -> list[int]:
    return [len(set(point["sources"][source][:PICK_SIZE]) & point["actual"]) for point in points]


def slot_ticket(sources: Mapping[str, Sequence[int]], slots: Sequence[tuple[str, int]]) -> list[int]:
    numbers = []
    for slot in slots:
        value = slot_value({"sources": sources}, slot)
        if value and value not in numbers:
            numbers.append(value)
        if len(numbers) == PICK_SIZE:
            return numbers
    return fill_numbers(numbers, sources)


def slot_value(point: Mapping[str, Any], slot: tuple[str, int]) -> int:
    values = point["sources"][slot[0]]
    index = slot[1] - 1
    return int(values[index]) if index < len(values) else 0


def fill_numbers(seed: Sequence[int], sources: Mapping[str, Sequence[int]]) -> list[int]:
    numbers = list(seed)
    for source in FALLBACK_ORDER:
        for value in sources[source]:
            number = int(value)
            if number not in numbers:
                numbers.append(number)
            if len(numbers) == PICK_SIZE:
                return numbers
    raise ValueError("cannot fill slot ticket")


def hit_metric(hits: Sequence[int]) -> dict[str, Any]:
    cost = profit.NOTE_COST * len(hits)
    payout = sum(profit.PAYOUTS[PICK_SIZE].get(hit, 0.0) for hit in hits)
    counter = Counter(hits)
    return {
        "n": len(hits),
        "avg": round(mean(hits), 4),
        "ge3": sum(hit >= 3 for hit in hits),
        "ge4": sum(hit >= 4 for hit in hits),
        "ge5": counter[PICK_SIZE],
        "payout": payout,
        "cost": cost,
        "net": payout - cost,
        "roi": round(payout / cost, 4) if cost else 0.0,
        "exact": dict(sorted(counter.items())),
    }


def robust_score(row: Mapping[str, Any]) -> float:
    averages = [segment["avg"] for segment in row["cal_segments"]]
    return min(averages) * 1.2 + row["cal"]["avg"] * 0.5 + averages[-1] * 0.3 - pstdev(averages) * 0.4 + row["cal"]["ge4"] * 0.01 + row["cal"]["ge5"] * 0.03


def robust_key(row: Mapping[str, Any]) -> tuple[float, float, int]:
    return row["robust_score"], row["cal"]["avg"], row["cal"]["ge4"]


def cal_avg_key(row: Mapping[str, Any]) -> tuple[float, int, int]:
    return row["cal"]["avg"], row["cal"]["ge4"], row["cal"]["ge5"]


def validation_key(row: Mapping[str, Any]) -> tuple[float, int, int]:
    return row["val"]["avg"], row["val"]["ge5"], row["val"]["ge4"]


def no_drop(row: Mapping[str, Any], baseline: Mapping[str, Any]) -> bool:
    return row["val"]["avg"] >= baseline["val"]["avg"] and row["val"]["ge4"] >= baseline["val"]["ge4"] and row["val"]["ge3"] >= baseline["val"]["ge3"]
