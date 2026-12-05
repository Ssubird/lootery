#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core state-native features and number scoring."""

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


from collections import Counter
from dataclasses import dataclass
from statistics import mean
from typing import Any, Mapping, Sequence


NUMBERS = tuple(range(1, 81))
PICK_SIZE = 5
COLD_WINDOW = 50
HOT_WINDOW = 12
RECENT_WINDOW = 12
COLD_FRONT_SIZE = 5
COLD_ANCHOR_SIZE = 20
ATT_ANCHOR_SIZE = 16
MAX_ATT_RANK = 79
ZONE_DIVISOR = 10
NEAR_SELF_WEIGHT = 0.5
NEAR_ONE_WEIGHT = 0.82
NEAR_TWO_WEIGHT = 0.55
COLD_THRESHOLDS = (1.0833, 1.4167, 1.6667)
COLD_BOOSTS = (0.6, 1.0, 1.4)
ATT_WEIGHTS = (0.5, 0.9, 1.3)
ANCHOR_WEIGHTS = (0.0, 0.7, 1.1)
COLD_BASE_WEIGHT = 0.45
HOT_ON_WEIGHT = 0.35
HOT_OFF_WEIGHT = 0.55
OMIT_BASE_WEIGHT = 0.45
PRESSURE_WEIGHT = 0.04
MAX_PRESSURE = 6.0
REPEAT_WEIGHT = 0.2
NEAR_WEIGHT = 0.45
TAIL_WEIGHT = 0.28
ZONE_BASE_WEIGHT = 0.22
TURNOVER_WEIGHT = 0.04
COLD_FRONT_ON_WEIGHT = 0.65
COLD_FRONT_OFF_WEIGHT = 0.15
ANCHOR_OFF_SCALE = 0.35


@dataclass(frozen=True)
class NativeConfig:
    cold_threshold: float
    cold_boost: float
    att_weight: float
    anchor_weight: float


@dataclass(frozen=True)
class Snapshot:
    features: Mapping[int, Mapping[str, float]]
    state: Mapping[str, float]
    cold20: tuple[int, ...]


@dataclass(frozen=True)
class FeatureContext:
    index: int
    c50: Mapping[int, int]
    c12: Mapping[int, int]
    omits: Mapping[int, int]
    last: frozenset[int]
    cold_rank: tuple[int, ...]
    recent_hits: float


@dataclass(frozen=True)
class BuildTables:
    c50: Sequence[Mapping[int, int]]
    c12: Sequence[Mapping[int, int]]
    omits: Sequence[Mapping[int, int]]
    ranks: Sequence[Sequence[int]]
    recent: Sequence[float]


@dataclass(frozen=True)
class BaseContext:
    feature: FeatureContext
    zones: Mapping[int, int]
    tails: Mapping[int, int]
    cold_front: frozenset[int]
    cold_span: int
    max_omit: int


@dataclass(frozen=True)
class ScoreContext:
    weights: Mapping[str, float]
    att_pos: Mapping[int, int]
    anchor: int


def row_numbers(row: Mapping[str, Any]) -> frozenset[int]:
    return frozenset(int(value) for value in row["numbers"])


def count_series(rows: Sequence[Mapping[str, Any]], window: int) -> list[Counter[int]]:
    counts: Counter[int] = Counter({number: 0 for number in NUMBERS})
    series: list[Counter[int]] = []
    for index in range(len(rows) + 1):
        series.append(counts.copy())
        if index >= len(rows):
            continue
        counts.update(row_numbers(rows[index]))
        if index >= window:
            counts.subtract(row_numbers(rows[index - window]))
    return series


def omission_series(rows: Sequence[Mapping[str, Any]]) -> list[dict[int, int]]:
    last_seen: dict[int, int | None] = {number: None for number in NUMBERS}
    series: list[dict[int, int]] = []
    for index in range(len(rows) + 1):
        series.append({n: index if last_seen[n] is None else index - last_seen[n] for n in NUMBERS})
        if index < len(rows):
            for number in row_numbers(rows[index]):
                last_seen[number] = index
    return series


def cold_rank(counts: Mapping[int, int]) -> tuple[int, ...]:
    return tuple(sorted(NUMBERS, key=lambda number: (counts[number], number)))


def recent_hit_series(rows: Sequence[Mapping[str, Any]], ranks: Sequence[Sequence[int]]) -> list[float]:
    hits = [len(set(ranks[index][:PICK_SIZE]) & row_numbers(row)) for index, row in enumerate(rows)]
    prefix = [0]
    for value in hits:
        prefix.append(prefix[-1] + value)
    return [recent_mean(index, prefix) for index in range(len(rows) + 1)]


def recent_mean(index: int, prefix: Sequence[int]) -> float:
    if index < COLD_WINDOW + RECENT_WINDOW:
        return 0.0
    total = prefix[index] - prefix[index - RECENT_WINDOW]
    return round(total / RECENT_WINDOW, 4)


def build_snapshots(rows: Sequence[Mapping[str, Any]]) -> list[Snapshot]:
    tables = build_tables(rows)
    return [snapshot_at(rows, index, tables) for index in range(len(rows) + 1)]


def build_tables(rows: Sequence[Mapping[str, Any]]) -> BuildTables:
    c50 = count_series(rows, COLD_WINDOW)
    c12 = count_series(rows, HOT_WINDOW)
    omits = omission_series(rows)
    ranks = [cold_rank(counts) for counts in c50]
    recent = recent_hit_series(rows, ranks)
    return BuildTables(c50, c12, omits, ranks, recent)


def snapshot_at(rows: Sequence[Mapping[str, Any]], index: int, tables: BuildTables) -> Snapshot:
    last = row_numbers(rows[index - 1]) if index > 0 else frozenset()
    ctx = FeatureContext(index, tables.c50[index], tables.c12[index], tables.omits[index], last, tuple(tables.ranks[index]), tables.recent[index])
    cold20 = tuple(tables.ranks[index][:COLD_ANCHOR_SIZE])
    return Snapshot(feature_map(ctx), state_map(ctx, tables.ranks), cold20)


def state_map(ctx: FeatureContext, ranks: Sequence[Sequence[int]]) -> dict[str, float]:
    cold5 = ctx.cold_rank[:PICK_SIZE]
    counts = [ctx.c50[number] for number in cold5]
    previous = ranks[ctx.index - 1][:PICK_SIZE] if ctx.index > COLD_WINDOW else ()
    turnover = PICK_SIZE - len(set(cold5) & set(previous)) if previous else PICK_SIZE
    return {"cold_recent": ctx.recent_hits, "cold_pressure": round(12.5 - mean(counts), 4), "cold_turnover": float(turnover)}


def feature_map(ctx: FeatureContext) -> dict[int, dict[str, float]]:
    zones = grouped_counts(ctx.c50, by_zone=True)
    tails = grouped_counts(ctx.c12, by_zone=False)
    base = BaseContext(ctx, zones, tails, frozenset(ctx.cold_rank[:COLD_FRONT_SIZE]), cold_span(ctx.c50), max_omit(ctx.omits))
    return {number: base_features(base, number) for number in NUMBERS}


def grouped_counts(counts: Mapping[int, int], by_zone: bool) -> Counter[int]:
    grouped: Counter[int] = Counter()
    for number, count in counts.items():
        grouped[(number - 1) // ZONE_DIVISOR if by_zone else number % ZONE_DIVISOR] += count
    return grouped


def cold_span(counts: Mapping[int, int]) -> int:
    return max(1, max(counts.values()) - min(counts.values()))


def max_omit(omits: Mapping[int, int]) -> int:
    return max(1, max(omits.values()))


def base_features(ctx: BaseContext, number: int) -> dict[str, float]:
    feature = ctx.feature
    zone = (number - 1) // ZONE_DIVISOR
    return {
        "cold": (max(feature.c50.values()) - feature.c50[number]) / ctx.cold_span,
        "hot": feature.c12[number] / max(1, max(feature.c12.values())),
        "omit": feature.omits[number] / ctx.max_omit,
        "repeat": 1.0 if number in feature.last else 0.0,
        "near": near_score(number, feature.last),
        "tail": ctx.tails[number % ZONE_DIVISOR] / max(1, max(ctx.tails.values())),
        "zone": 1.0 - ctx.zones[zone] / max(1, max(ctx.zones.values())),
        "cold_front": 1.0 if number in ctx.cold_front else 0.0,
    }


def near_score(number: int, last: frozenset[int]) -> float:
    if number in last:
        return NEAR_SELF_WEIGHT
    if any(number + offset in last for offset in (-1, 1)):
        return 1.0
    if any(number + offset in last for offset in (-2, 2)):
        return NEAR_TWO_WEIGHT
    return 0.0


def config_grid() -> list[NativeConfig]:
    return [NativeConfig(t, b, a, h) for t in COLD_THRESHOLDS for b in COLD_BOOSTS for a in ATT_WEIGHTS for h in ANCHOR_WEIGHTS]


def native_weights(state: Mapping[str, float], cfg: NativeConfig) -> dict[str, float]:
    cold_on = state["cold_recent"] >= cfg.cold_threshold
    return {
        "cold": COLD_BASE_WEIGHT + (cfg.cold_boost if cold_on else 0.0),
        "hot": HOT_ON_WEIGHT if cold_on else HOT_OFF_WEIGHT,
        "omit": OMIT_BASE_WEIGHT + min(state["cold_pressure"], MAX_PRESSURE) * PRESSURE_WEIGHT,
        "repeat": REPEAT_WEIGHT,
        "near": NEAR_WEIGHT,
        "tail": TAIL_WEIGHT,
        "zone": ZONE_BASE_WEIGHT + state["cold_turnover"] * TURNOVER_WEIGHT,
        "cold_front": COLD_FRONT_ON_WEIGHT if cold_on else COLD_FRONT_OFF_WEIGHT,
        "attention": cfg.att_weight,
        "anchor": cfg.anchor_weight if cold_on else cfg.anchor_weight * ANCHOR_OFF_SCALE,
    }


def rank_ticket(snapshot: Snapshot, att_rank: Sequence[int], cfg: NativeConfig) -> list[int]:
    weights = native_weights(snapshot.state, cfg)
    att_pos = {number: pos for pos, number in enumerate(att_rank)}
    anchor = cold_anchor(att_rank, snapshot.cold20)
    score_ctx = ScoreContext(weights, att_pos, anchor)
    scores = {number: number_score(snapshot.features[number], number, score_ctx) for number in NUMBERS}
    return sorted(NUMBERS, key=lambda number: (-scores[number], number))


def number_score(features: Mapping[str, float], number: int, ctx: ScoreContext) -> float:
    total = sum(features[name] * ctx.weights[name] for name in features)
    total += ctx.weights["attention"] * (1.0 - ctx.att_pos.get(number, MAX_ATT_RANK) / MAX_ATT_RANK)
    return total + ctx.weights["anchor"] * anchor_score(number, ctx.anchor)


def cold_anchor(att_rank: Sequence[int], cold20: Sequence[int]) -> int:
    cold_set = set(cold20)
    for number in att_rank[:ATT_ANCHOR_SIZE]:
        if number in cold_set:
            return int(number)
    return int(att_rank[0])


def anchor_score(number: int, anchor: int) -> float:
    gap = abs(number - anchor)
    if gap == 0:
        return 1.0
    if gap == 1:
        return NEAR_ONE_WEIGHT
    if gap == 2:
        return NEAR_TWO_WEIGHT
    return 0.0
