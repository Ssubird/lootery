#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Backtest the gpt.md style rulebook as an independent signal."""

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


import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from meta_fusion_data import PROJECT_ROOT, hit_count, read_json
from mingpan_data_utils import NUMBER_MAX, NUMBER_MIN, extract_numbers, sort_records, zone


RECENT_N = 30
LONG_N = 200
STREAK_N = 20
POOL_SIZE = 15
PACK_SIZE = 5
WINDOW = 30
STAR_TAIL_PREF = {
    "\u5929\u673a": {3, 8},
    "\u5929\u6881": {0, 5},
    "\u7d2b\u5fae": {4, 9},
    "\u592a\u9634": {1, 6},
    "\u5929\u540c": {2, 7},
    "\u5de8\u95e8": {4, 5},
}
WEIGHTS = {
    "same_chart": 3.0,
    "recent_hot": 1.8,
    "long_hot": 1.0,
    "tail_pref": 2.2,
    "tail_drift": 0.8,
    "cold_rebound": 1.0,
    "hot_streak": 0.8,
}


def counter(records: Sequence[Mapping[str, Any]]) -> Counter:
    counts: Counter = Counter()
    for record in records:
        counts.update(extract_numbers(dict(record)))
    return counts


def window(records: Sequence[Mapping[str, Any]], size: int) -> Sequence[Mapping[str, Any]]:
    return records[-size:] if len(records) > size else records


def omission_map(records: Sequence[Mapping[str, Any]]) -> Dict[int, int]:
    last_seen = {number: None for number in range(NUMBER_MIN, NUMBER_MAX + 1)}
    for distance, record in enumerate(reversed(records), start=1):
        for number in extract_numbers(dict(record)):
            if last_seen[number] is None:
                last_seen[number] = distance
    return {number: int(last_seen[number] or (len(records) + 1)) for number in last_seen}


def target_stars(target: Mapping[str, Any]) -> List[str]:
    daily = target["daily_energy"].get("mutagen") or []
    hourly = target["hourly_energy"].get("mutagen") or []
    return [str(star) for star in daily + hourly]


def preferred_tails(stars: Iterable[str]) -> set[int]:
    tails: set[int] = set()
    for star in stars:
        tails |= STAR_TAIL_PREF.get(star, set())
    return tails


def breath_state(target: Mapping[str, Any]) -> str:
    daily = target["daily_energy"]
    hourly = target["hourly_energy"]
    if daily["branch"] in {"辰", "戌", "丑", "未"} or hourly["branch"] in {"辰", "戌", "丑", "未"}:
        return "hold"
    if daily["stem"] in {"甲", "乙", "丙", "丁"} or hourly["stem"] in {"甲", "乙", "丙", "丁"}:
        return "exhale"
    if daily["stem"] in {"庚", "辛", "壬", "癸"} or hourly["stem"] in {"庚", "辛", "壬", "癸"}:
        return "inhale"
    return "exhale"


def same_chart(history: Sequence[Mapping[str, Any]], target: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    daily = target["daily_energy"]
    hourly = target["hourly_energy"]
    return [
        record for record in history
        if record["daily_energy"]["stem"] == daily["stem"]
        and record["daily_energy"]["branch"] == daily["branch"]
        and record["hourly_energy"]["stem"] == hourly["stem"]
        and record["hourly_energy"]["branch"] == hourly["branch"]
    ]


def score_numbers(history: Sequence[Mapping[str, Any]], target: Mapping[str, Any]) -> tuple[Dict[int, float], Counter]:
    recent = counter(window(history, RECENT_N))
    long = counter(window(history, LONG_N))
    streak = counter(window(history, STREAK_N))
    omit = omission_map(history)
    same_counts = counter(same_chart(history, target))
    tails = preferred_tails(target_stars(target))
    drift = {(tail + 1) % 10 for tail in tails}
    return build_scores(recent, long, streak, omit, same_counts, tails, drift), same_counts


def build_scores(recent: Counter, long: Counter, streak: Counter, omit: Mapping[int, int], same: Counter, tails: set[int], drift: set[int]) -> Dict[int, float]:
    scores = {}
    for number in range(NUMBER_MIN, NUMBER_MAX + 1):
        score = WEIGHTS["same_chart"] * math.log1p(same[number])
        score += WEIGHTS["recent_hot"] * math.log1p(recent[number])
        score += WEIGHTS["long_hot"] * math.log1p(long[number])
        score += WEIGHTS["tail_pref"] if number % 10 in tails else 0.0
        score += WEIGHTS["tail_drift"] if number % 10 in drift else 0.0
        score += WEIGHTS["cold_rebound"] * min(omit[number] / 30.0, 1.5)
        score += WEIGHTS["hot_streak"] * min(streak[number] / 5.0, 1.5)
        scores[number] = score
    return scores


def neighbor_candidates(core: Sequence[int], state: str) -> set[int]:
    offsets = {"exhale": (1, 2), "inhale": (-1, -2), "hold": (-1, 1)}[state]
    return {number + offset for number in core for offset in offsets if NUMBER_MIN <= number + offset <= NUMBER_MAX}


def build_pool(history: Sequence[Mapping[str, Any]], target: Mapping[str, Any]) -> Dict[str, Any]:
    scores, same_counts = score_numbers(history, target)
    ranked = [number for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
    core = sorted(ranked[:40], key=lambda number: (same_counts[number], scores[number]), reverse=True)[:3]
    state = breath_state(target)
    seed = set(core) | neighbor_candidates(core, state)
    seed |= {max(range(1, 81), key=omission_map(history).get), counter(window(history, RECENT_N)).most_common(1)[0][0]}
    pool = fill_pool(seed, ranked)
    return {"pool15": sorted(pool), "core": core, "state": state, "tickets": build_tickets(sorted(pool), core)}


def fill_pool(seed: set[int], ranked: Sequence[int]) -> set[int]:
    pool = set(seed)
    for number in ranked:
        if len(pool) >= POOL_SIZE:
            return pool
        if number not in pool and zone_count(pool, zone(number)) < 6:
            pool.add(number)
    return set(list(pool)[:POOL_SIZE])


def zone_count(numbers: Iterable[int], target_zone: str) -> int:
    return sum(1 for number in numbers if zone(number) == target_zone)


def build_tickets(pool: Sequence[int], core: Sequence[int]) -> List[List[int]]:
    combos = itertools.combinations(pool, 5)
    ranked = sorted(combos, key=lambda combo: ticket_score(combo, set(core)), reverse=True)
    selected: List[List[int]] = []
    for combo in ranked:
        if all(len(set(combo) & set(existing)) <= 2 for existing in selected):
            selected.append(list(combo))
        if len(selected) == PACK_SIZE:
            return selected
    return selected


def ticket_score(ticket: Sequence[int], core: set[int]) -> float:
    zones = {zone(number) for number in ticket}
    tails = {number % 10 for number in ticket}
    return 3.0 * len(set(ticket) & core) + 0.5 * len(zones) + 0.2 * len(tails)


def metric(values: Sequence[int]) -> Dict[str, Any]:
    full = [1 if value >= 5 else 0 for value in values]
    windows = [sum(full[index:index + WINDOW]) for index in range(max(1, len(full) - WINDOW + 1))]
    return {
        "n": len(values),
        "avg": round(mean(values), 4),
        "ge3": sum(value >= 3 for value in values),
        "ge4": sum(value >= 4 for value in values),
        "ge5": sum(full),
        "max_window_ge5": max(windows) if windows else 0,
    }


def evaluate(records: Sequence[Mapping[str, Any]], issues: int) -> Dict[str, Any]:
    rows = []
    start = max(1, len(records) - issues)
    for index in range(start, len(records)):
        outputs = build_pool(records[:index], records[index])
        actual = set(extract_numbers(dict(records[index])))
        rows.append(row_metrics(records[index], outputs, actual))
    return summarize(rows)


def row_metrics(target: Mapping[str, Any], outputs: Mapping[str, Any], actual: set[int]) -> Dict[str, Any]:
    tickets = outputs["tickets"]
    return {
        "period": str(target["period"]),
        "pool_hits": hit_count(outputs["pool15"], actual),
        "single_hits": hit_count(tickets[0], actual) if tickets else 0,
        "pack_best_hits": max(hit_count(ticket, actual) for ticket in tickets) if tickets else 0,
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return {
        "scope": [len(rows), rows[0]["period"], rows[-1]["period"]],
        "pool15": metric([int(row["pool_hits"]) for row in rows]),
        "single": metric([int(row["single_hits"]) for row in rows]),
        "pack5": metric([int(row["pack_best_hits"]) for row in rows]),
    }


def current_prediction() -> Dict[str, Any]:
    records = sort_records(read_json(PROJECT_ROOT / "data/full/keno8_charts_lite.json"))
    predict = sort_records(read_json(PROJECT_ROOT / "data/predict/keno8_predict_data.json"))
    target = predict[-1]
    output = build_pool(records, target)
    return {"period": str(target["period"]), **output}


def write_outputs(report: Mapping[str, Any]) -> Dict[str, Path]:
    out_dir = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "keno8_agent_gpt_style.json"
    md_path = out_dir / "keno8_agent_gpt_style.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(report), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Agent GPT Style", "", f"- validation_scope: {report['validation']['scope']}", ""]
    for key in ("pool15", "single", "pack5"):
        lines.append(f"- {key}: {report['validation'][key]}")
    lines += ["", "## Current", "", f"- period: {report['current']['period']}", f"- core: {report['current']['core']}", f"- pool15: {report['current']['pool15']}"]
    for index, ticket in enumerate(report["current"]["tickets"], start=1):
        lines.append(f"- ticket{index}: {ticket}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--issues", type=int, default=180)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = sort_records(read_json(PROJECT_ROOT / "data/full/keno8_charts_lite.json"))
    report = {"validation": evaluate(records, args.issues), "current": current_prediction()}
    paths = write_outputs(report)
    print(json.dumps({key: str(value) for key, value in paths.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
