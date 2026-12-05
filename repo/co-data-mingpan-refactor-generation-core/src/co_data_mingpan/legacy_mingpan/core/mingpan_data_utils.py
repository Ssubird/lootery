#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data utilities and constants for mingpan lottery analysis."""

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
from typing import Any, Dict, List, Sequence, Tuple


NUMBER_MIN = 1
NUMBER_MAX = 80
TAIL_COUNT = 10
PARITY_DIVISOR = 2
RECENT_WINDOW = 30
MID_WINDOW = 60
LONG_WINDOW = 200
STREAK_WINDOW = 20
DEFAULT_POOL_SIZE = 15
DEFAULT_CORE_SIZE = 3
DEFAULT_TARGET_INDEX = -1
BACKUP_SIZE = 10
PICK5_SIZE = 5
DANTUO_DAN_SIZE = 3
DANTUO_TUO_SIZE = 5
DANTUO_PAIR_SIZE = PICK5_SIZE - DANTUO_DAN_SIZE
TOP_TAIL_COUNT = 3
ZONE_SOFT_CAP = 6
LOW_ZONE_MAX = 26
MID_ZONE_MAX = 53
SIZE_SPLIT = 40
MIN_SAME_CHART_SAMPLES = 3
COLD_NORMALIZER = 30.0
COLD_BONUS_CAP = 1.5
STREAK_NORMALIZER = 5.0
STREAK_BONUS_CAP = 1.5
MIN_DRIFT_LIFT_BONUS = 1.0

WEIGHTS = {
    "same_chart": 3.0,
    "same_mutagen": 0.6,
    "recent_hot": 1.8,
    "mid_hot": 1.0,
    "long_hot": 1.0,
    "tail_pref": 1.7,
    "tail_drift": 0.8,
    "theory_tail": 0.1,
    "meihua_tail": 0.05,
    "cold_rebound": 0.6,
    "hot_streak": 0.4,
}

EXHALE_STEMS = {"甲", "乙", "丙", "丁"}
INHALE_STEMS = {"庚", "辛", "壬", "癸"}
HOLD_BRANCHES = {"辰", "戌", "丑", "未"}
ELEMENT_BY_TAIL = {
    1: "水", 6: "水",
    2: "火", 7: "火",
    3: "木", 8: "木",
    4: "金", 9: "金",
    5: "土", 0: "土",
}


@dataclass(frozen=True, kw_only=True)
class AnalysisOptions:
    game: str = "keno8"
    pool_size: int = DEFAULT_POOL_SIZE
    core_size: int = DEFAULT_CORE_SIZE
    target_index: int = -1
    use_theory: bool = True
    use_meihua: bool = True


def period_key(record: Dict[str, Any]) -> Tuple[int, str]:
    period = str(record.get("period", ""))
    if not period:
        raise ValueError("记录缺少 period 字段")
    return int(period), period


def sort_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(records, key=period_key)


def extract_numbers(record: Dict[str, Any]) -> List[int]:
    raw_numbers = record.get("numbers")
    if not isinstance(raw_numbers, list):
        raise ValueError(f"期号 {record.get('period')} 缺少 numbers 列表")
    return [int(value) for value in raw_numbers]


def energy(record: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = record.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"期号 {record.get('period')} 缺少 {key}")
    for field in ("stem", "branch", "mutagen"):
        if field not in value:
            raise ValueError(f"期号 {record.get('period')} 的 {key} 缺少 {field}")
    return value


def target_mutagens(record: Dict[str, Any]) -> List[str]:
    stars: List[str] = []
    for key in ("daily_energy", "hourly_energy"):
        stars.extend(str(star) for star in energy(record, key).get("mutagen") or [])
    return sorted(set(stars))


def split_records(records: Sequence[Dict[str, Any]], target_index: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    ordered = sort_records(records)
    if not ordered:
        raise ValueError("输入数据为空")
    index = target_index if target_index >= 0 else len(ordered) + target_index
    if index <= 0 or index >= len(ordered):
        raise ValueError("target-index 必须指向至少有一条历史记录之后的目标期")
    return ordered[:index], ordered[index]


def records_with_numbers(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [record for record in records if extract_numbers(record)]


def recent(records: Sequence[Dict[str, Any]], size: int) -> List[Dict[str, Any]]:
    return list(records[-size:]) if len(records) > size else list(records)


def number_counter(records: Sequence[Dict[str, Any]]) -> Counter:
    counter: Counter = Counter()
    for record in records:
        counter.update(extract_numbers(record))
    return counter


def tail_counter(records: Sequence[Dict[str, Any]]) -> Counter:
    counter: Counter = Counter()
    for number, count in number_counter(records).items():
        counter[number % TAIL_COUNT] += count
    return counter


def omission_map(records: Sequence[Dict[str, Any]]) -> Dict[int, int]:
    last_seen = {number: None for number in range(NUMBER_MIN, NUMBER_MAX + 1)}
    for distance, record in enumerate(reversed(records), start=1):
        for number in extract_numbers(record):
            if last_seen[number] is None:
                last_seen[number] = distance
    return {
        number: int(last_seen[number] or (len(records) + 1))
        for number in range(NUMBER_MIN, NUMBER_MAX + 1)
    }


def same_chart_records(history: Sequence[Dict[str, Any]], target: Dict[str, Any]) -> List[Dict[str, Any]]:
    td = energy(target, "daily_energy")
    th = energy(target, "hourly_energy")
    return [
        record for record in history
        if energy(record, "daily_energy")["stem"] == td["stem"]
        and energy(record, "daily_energy")["branch"] == td["branch"]
        and energy(record, "hourly_energy")["stem"] == th["stem"]
        and energy(record, "hourly_energy")["branch"] == th["branch"]
    ]


def same_mutagen_records(history: Sequence[Dict[str, Any]], target: Dict[str, Any]) -> List[Dict[str, Any]]:
    target_stars = set(target_mutagens(target))
    return [record for record in history if set(target_mutagens(record)) == target_stars]


def zone(number: int) -> str:
    if number <= LOW_ZONE_MAX:
        return "L"
    if number <= MID_ZONE_MAX:
        return "M"
    return "H"


def neighbor_candidates(core: Sequence[int], state: str) -> List[int]:
    offsets = {"exhale": (1, 2), "inhale": (-1, -2), "hold": (-1, 1)}[state]
    candidates = {
        number + offset
        for number in core
        for offset in offsets
        if NUMBER_MIN <= number + offset <= NUMBER_MAX
    }
    return sorted(candidates)
