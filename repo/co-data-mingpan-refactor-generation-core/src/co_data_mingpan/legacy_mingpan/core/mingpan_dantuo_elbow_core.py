#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dantuo and pool-size elbow search for the pure mingpan line."""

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
import math
from collections import Counter
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any, Mapping, Sequence

import experiment_mingpan_line_fusion as ming
import experiment_playtype_profit as profit


PICK_SIZE = 5
SPLIT = 120
CONFIG_LIMIT = 12
POOL_SIZES = (5, 6, 8, 10, 12, 15, 20, 28)
TOP_NS = (8, 10, 12, 15)
MAX_NOTES = 56
DAN_POSITION_LIMIT = 8
POSITION_POOL = 10
AVG_ELBOW_RATIO = 0.88


@dataclass(frozen=True)
class Candidate:
    name: str
    config: ming.Config


@dataclass(frozen=True)
class Structure:
    top_n: int
    dan_count: int
    tuo_count: int
    dan_pos: tuple[int, ...]
    tuo_pos: tuple[int, ...]


def build_report() -> dict[str, Any]:
    points = ming.load_points()
    candidates = preselect_candidates(points)
    pool_rows = strict_pool_rows(points, candidates)
    dantuo_rows = strict_dantuo_rows(points, candidates)
    turnpoints = select_turnpoints(dantuo_rows)
    return {
        "scope": [len(points), points[0]["period"], points[-1]["period"]],
        "split": {"calibration": SPLIT, "validation": len(points) - SPLIT},
        "preselected_configs": len(candidates),
        "pool_size_strict": pool_rows,
        "dantuo_strict_by_notes": dantuo_rows,
        "dantuo_pareto_validation": pareto_rows(dantuo_rows),
        "selected_turnpoints": turnpoints,
        "current": {name: current_pack(row) for name, row in turnpoints.items()},
    }


def preselect_candidates(points: Sequence[Mapping[str, Any]]) -> list[Candidate]:
    cal = points[:SPLIT]
    scored = []
    for index, config in enumerate(ming.config_grid()):
        ranks = ranked_rows(cal, config)
        metrics = [pool_metric(cal, ranks, size) for size in (10, 15, 20)]
        score = metrics[0]["avg"] * 0.45 + metrics[1]["avg"] * 0.35 + metrics[2]["avg"] * 0.2
        score += metrics[1]["ge5"] / len(cal) + metrics[1]["ge4"] / len(cal) * 0.15
        scored.append((score, Candidate(f"cfg_{index}", config)))
    return dedupe_candidates([row for _, row in sorted(scored, key=lambda item: item[0], reverse=True)[:CONFIG_LIMIT]])


def ranked_rows(points: Sequence[Mapping[str, Any]], config: ming.Config) -> list[list[int]]:
    return [ming.rank_numbers(point["sources"], config) for point in points]


def dedupe_candidates(rows: Sequence[Candidate]) -> list[Candidate]:
    result: list[Candidate] = []
    seen = set()
    for row in rows:
        key = tuple(sorted(asdict(row.config).items()))
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def strict_pool_rows(points: Sequence[Mapping[str, Any]], candidates: Sequence[Candidate]) -> list[dict[str, Any]]:
    rows = []
    for size in POOL_SIZES:
        evaluated = [pool_row(points, candidate, size) for candidate in candidates]
        rows.append(max(evaluated, key=lambda row: pool_key(row["cal"])))
    return rows


def pool_row(points: Sequence[Mapping[str, Any]], candidate: Candidate, size: int) -> dict[str, Any]:
    cal, val = points[:SPLIT], points[SPLIT:]
    cal_ranks = ranked_rows(cal, candidate.config)
    val_ranks = ranked_rows(val, candidate.config)
    return {
        "pool_size": size,
        "candidate": candidate.name,
        "config": asdict(candidate.config),
        "cal": pool_metric(cal, cal_ranks, size),
        "val": pool_metric(val, val_ranks, size),
    }


def pool_metric(points: Sequence[Mapping[str, Any]], ranks: Sequence[Sequence[int]], size: int) -> dict[str, Any]:
    hits = [len(set(rank[:size]) & point["actual"]) for point, rank in zip(points, ranks)]
    return hit_metric(hits)


def strict_dantuo_rows(points: Sequence[Mapping[str, Any]], candidates: Sequence[Candidate]) -> list[dict[str, Any]]:
    best: dict[int, dict[str, Any]] = {}
    for candidate in candidates:
        update_best_by_candidate(best, points, candidate)
    return sorted(best.values(), key=lambda row: row["notes"])


def update_best_by_candidate(best: dict[int, dict[str, Any]], points: Sequence[Mapping[str, Any]], candidate: Candidate) -> None:
    ranks = ranked_rows(points, candidate.config)
    actuals = [point["actual"] for point in points]
    for top_n in TOP_NS:
        flags = flags_for(ranks, actuals, top_n)
        for structure in structures(top_n, position_candidates(flags[:SPLIT])):
            row = dantuo_row(candidate, structure, flags)
            notes = row["notes"]
            if notes not in best or dantuo_key(row["cal"]) > dantuo_key(best[notes]["cal"]):
                best[notes] = row


def flags_for(ranks: Sequence[Sequence[int]], actuals: Sequence[set[int]], top_n: int) -> list[tuple[bool, ...]]:
    return [tuple(number in actual for number in rank[:top_n]) for rank, actual in zip(ranks, actuals)]


def position_candidates(flags: Sequence[Sequence[bool]]) -> tuple[int, ...]:
    scores = []
    for index in range(len(flags[0])):
        hits = sum(flag[index] for flag in flags)
        scores.append((hits, index + 1))
    ranked = [position for _, position in sorted(scores, reverse=True)]
    seed = list(range(1, min(5, len(flags[0])) + 1)) + ranked[:POSITION_POOL]
    return tuple(list(dict.fromkeys(seed))[:POSITION_POOL])


def structures(top_n: int, positions: Sequence[int]) -> list[Structure]:
    rows: list[Structure] = []
    for dan_count in range(0, PICK_SIZE):
        choose = PICK_SIZE - dan_count
        for tuo_count in range(choose, 9):
            if notes_for(tuo_count, choose) > MAX_NOTES or dan_count + tuo_count > top_n:
                continue
            rows.extend(structures_for_shape(top_n, dan_count, tuo_count, positions))
    return rows


def structures_for_shape(top_n: int, dan_count: int, tuo_count: int, positions: Sequence[int]) -> list[Structure]:
    dan_space = [pos for pos in positions if pos <= min(DAN_POSITION_LIMIT, top_n)]
    tuo_space = [pos for pos in positions if pos <= top_n]
    dan_combos = [()] if dan_count == 0 else itertools.combinations(dan_space, dan_count)
    rows: list[Structure] = []
    for dan_pos in dan_combos:
        rest = [position for position in tuo_space if position not in dan_pos]
        if len(rest) < tuo_count:
            continue
        rows.extend(Structure(top_n, dan_count, tuo_count, tuple(dan_pos), tuple(tuo)) for tuo in itertools.combinations(rest, tuo_count))
    return rows


def dantuo_row(candidate: Candidate, struct: Structure, flags: Sequence[Sequence[bool]]) -> dict[str, Any]:
    cal_hits, cal_payouts = evaluate_flags(flags[:SPLIT], struct)
    val_hits, val_payouts = evaluate_flags(flags[SPLIT:], struct)
    notes = notes_for(struct.tuo_count, PICK_SIZE - struct.dan_count)
    return {
        "notes": notes,
        "avg_cost": notes * profit.NOTE_COST,
        "numbers": struct.dan_count + struct.tuo_count,
        "candidate": candidate.name,
        "config": asdict(candidate.config),
        "structure": asdict(struct),
        "cal": money_metric(cal_hits, cal_payouts, notes),
        "val": money_metric(val_hits, val_payouts, notes),
    }


def evaluate_flags(flags: Sequence[Sequence[bool]], struct: Structure) -> tuple[list[int], list[float]]:
    hits, payouts = [], []
    for flag in flags:
        best, payout = result_for_flag(flag, struct)
        hits.append(best)
        payouts.append(payout)
    return hits, payouts


def result_for_flag(flag: Sequence[bool], struct: Structure) -> tuple[int, float]:
    dan_hits = sum(flag[position - 1] for position in struct.dan_pos)
    tuo_hits = sum(flag[position - 1] for position in struct.tuo_pos)
    choose = PICK_SIZE - struct.dan_count
    return int(dan_hits + min(tuo_hits, choose)), payout_for_counts(int(dan_hits), int(tuo_hits), choose, struct.tuo_count)


def payout_for_counts(dan_hits: int, tuo_hits: int, choose: int, tuo_count: int) -> float:
    total = 0.0
    for good in range(choose + 1):
        bad = choose - good
        if good <= tuo_hits and bad <= tuo_count - tuo_hits:
            total += math.comb(tuo_hits, good) * math.comb(tuo_count - tuo_hits, bad) * profit.PAYOUTS[PICK_SIZE].get(dan_hits + good, 0.0)
    return total


def money_metric(hits: Sequence[int], payouts: Sequence[float], notes: int) -> dict[str, Any]:
    cost = profit.NOTE_COST * notes * len(hits)
    payout = sum(payouts)
    row = hit_metric(hits)
    return {**row, "payout": round(payout, 2), "cost": round(cost, 2), "net": round(payout - cost, 2), "roi": round(payout / cost, 4)}


def hit_metric(hits: Sequence[int]) -> dict[str, Any]:
    counts = Counter(hits)
    return {
        "n": len(hits), "avg": round(mean(hits), 4), "ge3": sum(hit >= 3 for hit in hits),
        "ge4": sum(hit >= 4 for hit in hits), "ge5": counts[PICK_SIZE], "max": max(hits),
        "exact": dict(sorted(counts.items())),
    }


def current_pack(row: Mapping[str, Any]) -> dict[str, Any]:
    rank = ming.rank_numbers(ming.current_sources(), ming.Config(**row["config"]))
    struct = Structure(**row["structure"])
    dan = [rank[position - 1] for position in struct.dan_pos]
    tuo = [rank[position - 1] for position in struct.tuo_pos]
    return {"dan": dan, "tuo": tuo, "notes": row["notes"], "cost": row["avg_cost"], "numbers": row["numbers"], "structure": row["structure"]}


def notes_for(tuo_count: int, choose: int) -> int:
    return math.comb(tuo_count, choose)


def pool_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["avg"], row["ge5"], row["ge4"], row["ge3"]


def dantuo_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["ge5"], row["avg"], row["ge4"], row["roi"]


def select_turnpoints(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "cost_elbow": cost_elbow(rows),
        "jackpot_floor": jackpot_floor(rows),
        "high_hit_cap": max(rows, key=lambda row: (row["val"]["ge5"], row["val"]["avg"], -row["notes"])),
        "calibration_score": max(rows, key=lambda row: elbow_score(row["cal"], row["notes"], row["numbers"])),
    }


def cost_elbow(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    best_avg = max(row["val"]["avg"] for row in rows)
    threshold = best_avg * AVG_ELBOW_RATIO
    choices = [row for row in rows if row["val"]["avg"] >= threshold]
    return min(choices, key=lambda row: (row["notes"], -row["val"]["avg"]))


def jackpot_floor(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    choices = [row for row in rows if row["val"]["ge5"] > 0]
    return min(choices, key=lambda row: (row["notes"], -row["val"]["ge5"], -row["val"]["avg"]))


def elbow_score(metric: Mapping[str, Any], notes: int, numbers: int) -> float:
    return metric["avg"] + metric["ge5"] / metric["n"] * 1.4 + metric["ge4"] / metric["n"] * 0.25 - math.log2(notes) * 0.08 - numbers * 0.01


def pareto_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        if not dominated(row, rows):
            result.append(row)
    return sorted(result, key=lambda item: (item["notes"], -item["val"]["avg"]))


def dominated(row: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> bool:
    return any(other["notes"] <= row["notes"] and better_or_equal(other["val"], row["val"]) and other != row for other in rows)


def better_or_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return left["avg"] >= right["avg"] and left["ge5"] >= right["ge5"] and left["ge4"] >= right["ge4"]
