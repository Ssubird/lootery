#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mei Hua Yi Shu tags and tail-lift scoring for lottery records."""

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


from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from mingpan_data_utils import TAIL_COUNT, extract_numbers


MEIHUA_TAG_FIELD = "meihua_tags"
MEIHUA_MIN_DRAWS = 30
MEIHUA_MIN_LIFT = 1.12
MEIHUA_EVIDENCE_LIMIT = 5
BRANCH_VALUES = {
    "子": 1, "丑": 2, "寅": 3, "卯": 4,
    "辰": 5, "巳": 6, "午": 7, "未": 8,
    "申": 9, "酉": 10, "戌": 11, "亥": 12,
}
TRIGRAMS = (
    ("qian", "metal", (1, 1, 1)),
    ("dui", "metal", (0, 1, 1)),
    ("li", "fire", (1, 0, 1)),
    ("zhen", "wood", (0, 0, 1)),
    ("xun", "wood", (1, 1, 0)),
    ("kan", "water", (0, 1, 0)),
    ("gen", "earth", (1, 0, 0)),
    ("kun", "earth", (0, 0, 0)),
)
GENERATES = {
    ("metal", "water"),
    ("water", "wood"),
    ("wood", "fire"),
    ("fire", "earth"),
    ("earth", "metal"),
}
OVERCOMES = {
    ("metal", "wood"),
    ("wood", "earth"),
    ("earth", "water"),
    ("water", "fire"),
    ("fire", "metal"),
}


@dataclass(frozen=True, kw_only=True)
class MeihuaHex:
    name: str
    element: str
    lines: Tuple[int, ...]
    value: int
    upper_element: str
    lower_element: str


@dataclass(frozen=True, kw_only=True)
class MeihuaTailResult:
    tags: List[str]
    tail_scores: Dict[int, float]
    evidence: Dict[str, List[Dict[str, Any]]]


def empty_meihua_result() -> MeihuaTailResult:
    return MeihuaTailResult(
        tags=[],
        tail_scores={tail: 0.0 for tail in range(TAIL_COUNT)},
        evidence={},
    )


def attach_meihua_tags(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tagged_records: List[Dict[str, Any]] = []
    for record in records:
        tagged = dict(record)
        tagged[MEIHUA_TAG_FIELD] = meihua_tags(record)
        tagged_records.append(tagged)
    return tagged_records


def meihua_tags(record: Mapping[str, Any]) -> Tuple[str, ...]:
    date, primary, mutual, changing, moving = meihua_state(record)
    season = season_name(date.month)
    return tuple(sorted({
        f"mh.primary:{primary.name}",
        f"mh.primary_element:{primary.element}",
        f"mh.primary_tail:{primary.value % TAIL_COUNT}",
        f"mh.mutual:{mutual.name}",
        f"mh.mutual_element:{mutual.element}",
        f"mh.mutual_tail:{mutual.value % TAIL_COUNT}",
        f"mh.changing:{changing.name}",
        f"mh.changing_element:{changing.element}",
        f"mh.changing_tail:{changing.value % TAIL_COUNT}",
        f"mh.moving:{moving}",
        f"mh.season:{season}",
        f"mh.primary_changing:{primary.name}->{changing.name}",
        f"mh.element_flow:{primary.element}->{changing.element}",
        f"mh.body:{primary.upper_element}",
        f"mh.use:{primary.lower_element}",
        f"mh.body_use:{element_relation(primary.upper_element, primary.lower_element)}",
        f"mh.season_primary:{season}:{primary.element}",
    }))


def meihua_tail_analysis(history: Sequence[Dict[str, Any]], target: Dict[str, Any]) -> MeihuaTailResult:
    target_tags = record_tags(target)
    base_counts = Counter()
    tag_counts: Dict[str, Counter] = defaultdict(Counter)
    tag_draws: Counter = Counter()
    active_tags = set(target_tags)
    for record in history:
        tails = [number % TAIL_COUNT for number in extract_numbers(record)]
        base_counts.update(tails)
        for tag in active_tags.intersection(record_tags(record)):
            tag_draws[tag] += 1
            tag_counts[tag].update(tails)
    if not base_counts:
        raise ValueError("history has no numbers for meihua lift")
    return build_tail_result(target_tags, base_counts, tag_counts, tag_draws)


def record_tags(record: Mapping[str, Any]) -> Tuple[str, ...]:
    tags = record.get(MEIHUA_TAG_FIELD)
    if not isinstance(tags, (list, tuple)) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError(f"period {record.get('period')} missing valid {MEIHUA_TAG_FIELD}")
    return tuple(tags)


def meihua_state(record: Mapping[str, Any]) -> Tuple[datetime, MeihuaHex, MeihuaHex, MeihuaHex, int]:
    date = parse_date(record)
    hour = hour_branch_value(record)
    base_sum = date.year + date.month + date.day
    upper_index = (base_sum % 8 or 8) - 1
    lower_index = ((base_sum + hour) % 8 or 8) - 1
    moving = ((base_sum + base_sum + hour) % 6 or 6)
    primary = compose_hex(upper_index, lower_index)
    mutual = mutual_hex(primary)
    changing = changing_hex(primary, moving)
    return date, primary, mutual, changing, moving


def parse_date(record: Mapping[str, Any]) -> datetime:
    value = record.get("date")
    if not isinstance(value, str):
        raise ValueError(f"period {record.get('period')} missing date for meihua")
    return datetime.strptime(value, "%Y-%m-%d")


def hour_branch_value(record: Mapping[str, Any]) -> int:
    hourly = record.get("hourly_energy")
    if not isinstance(hourly, Mapping):
        raise ValueError(f"period {record.get('period')} missing hourly_energy")
    branch = hourly.get("branch")
    if branch not in BRANCH_VALUES:
        raise ValueError(f"period {record.get('period')} has invalid hour branch: {branch}")
    return BRANCH_VALUES[str(branch)]


def compose_hex(upper_index: int, lower_index: int) -> MeihuaHex:
    upper = TRIGRAMS[upper_index % 8]
    lower = TRIGRAMS[lower_index % 8]
    lines = tuple(lower[2] + upper[2])
    value = sum(bit << index for index, bit in enumerate(lines))
    return MeihuaHex(
        name=f"{upper[0]}_{lower[0]}",
        element=str(upper[1]),
        lines=lines,
        value=value,
        upper_element=str(upper[1]),
        lower_element=str(lower[1]),
    )


def mutual_hex(primary: MeihuaHex) -> MeihuaHex:
    middle = primary.lines[1:5]
    return compose_hex(trigram_index(middle[1:]), trigram_index(middle[:3]))


def changing_hex(primary: MeihuaHex, moving: int) -> MeihuaHex:
    lines = list(primary.lines)
    lines[moving - 1] = 1 - lines[moving - 1]
    return compose_hex(trigram_index(lines[3:]), trigram_index(lines[:3]))


def trigram_index(lines: Sequence[int]) -> int:
    for index, trigram in enumerate(TRIGRAMS):
        if trigram[2] == tuple(lines):
            return index
    raise ValueError(f"invalid trigram lines: {tuple(lines)}")


def element_relation(body: str, use: str) -> str:
    if body == use:
        return "same"
    if (use, body) in GENERATES:
        return "use_generates_body"
    if (body, use) in GENERATES:
        return "body_generates_use"
    if (use, body) in OVERCOMES:
        return "use_overcomes_body"
    if (body, use) in OVERCOMES:
        return "body_overcomes_use"
    return "neutral"


def season_name(month: int) -> str:
    if month in {3, 4, 5}:
        return "spring"
    if month in {6, 7, 8}:
        return "summer"
    if month in {9, 10, 11}:
        return "autumn"
    return "winter"


def build_tail_result(
    target_tags: Sequence[str],
    base_counts: Counter,
    tag_counts: Mapping[str, Counter],
    tag_draws: Counter,
) -> MeihuaTailResult:
    scores = {tail: 0.0 for tail in range(TAIL_COUNT)}
    evidence: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    base_total = sum(base_counts.values())
    for tag in target_tags:
        if tag_draws[tag] < MEIHUA_MIN_DRAWS:
            continue
        add_lifts(scores, evidence, tag, base_counts, base_total, tag_counts[tag], tag_draws[tag])
    return MeihuaTailResult(
        tags=list(target_tags),
        tail_scores={tail: round(value, 6) for tail, value in scores.items()},
        evidence=compact_evidence(evidence),
    )


def add_lifts(
    scores: Dict[int, float],
    evidence: Dict[str, List[Dict[str, Any]]],
    tag: str,
    base_counts: Counter,
    base_total: int,
    tag_counts: Counter,
    draws: int,
) -> None:
    tag_total = sum(tag_counts.values())
    for tail in range(TAIL_COUNT):
        lift = lift_ratio(tag_counts[tail], tag_total, base_counts[tail], base_total)
        if lift < MEIHUA_MIN_LIFT:
            continue
        scores[tail] += math.log(lift)
        evidence[str(tail)].append({"tag": tag, "lift": round(lift, 4), "draws": int(draws)})


def lift_ratio(tag_count: int, tag_total: int, base_count: int, base_total: int) -> float:
    if tag_total <= 0 or base_count <= 0 or base_total <= 0:
        raise ValueError("invalid lift denominator in meihua tail analysis")
    return (tag_count / tag_total) / (base_count / base_total)


def compact_evidence(evidence: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    compacted: Dict[str, List[Dict[str, Any]]] = {}
    for tail, rows in evidence.items():
        sorted_rows = sorted(rows, key=lambda row: (-float(row["lift"]), str(row["tag"])))
        compacted[tail] = sorted_rows[:MEIHUA_EVIDENCE_LIMIT]
    return compacted
