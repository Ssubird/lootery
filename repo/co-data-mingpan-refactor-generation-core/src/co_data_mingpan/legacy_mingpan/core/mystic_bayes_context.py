#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ziwei-derived Bayesian context extraction for lottery experiments."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True


import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

from meta_fusion_data import context_full_records, context_lite_records
from mingpan_data_utils import TAIL_COUNT, energy, extract_numbers, sort_records
from mingpan_theory import attach_theory_tags, record_tags


SHAPE_EVENTS = (
    "run.ge4",
    "run.ge5",
    "same_tail.ge5",
    "same_tail.ge6",
)
STEM_VALUES = {"甲": 1, "乙": 1, "丙": 2, "丁": 2, "戊": 3, "己": 3, "庚": 4, "辛": 4, "壬": 5, "癸": 5}
BRANCH_VALUES = {"子": 1, "午": 1, "丑": 1, "未": 1, "寅": 2, "申": 2, "卯": 2, "酉": 2, "辰": 3, "戌": 3, "巳": 3, "亥": 3}
BUREAU_ELEMENTS = {1: "wood", 2: "metal", 3: "water", 4: "fire", 5: "earth"}
MIN_TAG_DRAWS = 30
MIN_SHAPE_LIFT = 1.18
MIN_TAIL_LIFT = 1.06
PRIOR = 1.0
EVIDENCE_LIMIT = 5
TAIL_HIT_MIN = 5


@dataclass(frozen=True, kw_only=True)
class MysticContext:
    period: str
    element_tail_scores: Dict[int, float]
    shape_scores: Dict[str, float]
    evidence: Dict[str, List[Dict[str, Any]]]


def build_contexts(periods: Sequence[str]) -> Dict[str, MysticContext]:
    lite = sort_records(context_lite_records())
    full = context_full_records()
    tagged = attach_theory_tags(lite, full)
    wanted = set(periods)
    contexts: Dict[str, MysticContext] = {}
    for index, target in enumerate(tagged):
        period = str(target["period"])
        if period in wanted and extract_numbers(target):
            contexts[period] = context_for_target(tagged[:index], target)
    return contexts


def context_for_target(history: Sequence[Dict[str, Any]], target: Dict[str, Any]) -> MysticContext:
    shape_scores, shape_evidence = shape_lifts(history, target)
    tail_scores, tail_evidence = element_tail_lifts(history, target)
    return MysticContext(
        period=str(target["period"]),
        element_tail_scores=tail_scores,
        shape_scores=shape_scores,
        evidence={**shape_evidence, **tail_evidence},
    )


def bureau_element(stem: str, branch: str) -> str:
    if stem not in STEM_VALUES or branch not in BRANCH_VALUES:
        raise ValueError(f"unknown stem/branch for bureau element: {stem}{branch}")
    raw = STEM_VALUES[stem] + BRANCH_VALUES[branch]
    value = raw if raw <= 5 else raw - 5
    return BUREAU_ELEMENTS[value]


def element_tags(record: Mapping[str, Any]) -> tuple[str, ...]:
    tags = []
    for scope, key in (("daily", "daily_energy"), ("hourly", "hourly_energy")):
        flow = energy(dict(record), key)
        tags.append(f"{scope}.bureau_element:{bureau_element(flow['stem'], flow['branch'])}")
    return tuple(tags)


def all_context_tags(record: Mapping[str, Any]) -> Set[str]:
    return set(record_tags(record)) | set(element_tags(record))


def shape_flags(numbers: Sequence[int]) -> Dict[str, bool]:
    values = sorted(set(numbers))
    run_length = max_run_length(values)
    tail_counts = Counter(number % TAIL_COUNT for number in values)
    tail_max = max(tail_counts.values())
    return {
        "run.ge4": run_length >= 4,
        "run.ge5": run_length >= 5,
        "same_tail.ge5": tail_max >= 5,
        "same_tail.ge6": tail_max >= 6,
    }


def max_run_length(values: Sequence[int]) -> int:
    longest = 0
    current = 0
    previous = None
    for number in values:
        current = current + 1 if previous is not None and number == previous + 1 else 1
        longest = max(longest, current)
        previous = number
    return longest


def smoothed_lift(success: int, total: int, base_success: int, base_total: int) -> float:
    if total <= 0 or base_total <= 0:
        raise ValueError("invalid lift denominator")
    rate = (success + PRIOR) / (total + PRIOR * 2)
    base_rate = (base_success + PRIOR) / (base_total + PRIOR * 2)
    return rate / base_rate


def shape_lifts(history: Sequence[Dict[str, Any]], target: Mapping[str, Any]) -> tuple[Dict[str, float], Dict[str, List[Dict[str, Any]]]]:
    target_tags = all_context_tags(target)
    base_success = Counter()
    tag_success: Dict[str, Counter] = defaultdict(Counter)
    tag_draws: Counter = Counter()
    for record in history:
        flags = shape_flags(extract_numbers(record))
        base_success.update(event for event, active in flags.items() if active)
        for tag in target_tags & all_context_tags(record):
            tag_draws[tag] += 1
            tag_success[tag].update(event for event, active in flags.items() if active)
    return score_lift_events(target_tags, base_success, len(history), tag_success, tag_draws)


def score_lift_events(
    target_tags: Iterable[str],
    base_success: Counter,
    base_total: int,
    tag_success: Mapping[str, Counter],
    tag_draws: Counter,
) -> tuple[Dict[str, float], Dict[str, List[Dict[str, Any]]]]:
    components: Dict[str, List[float]] = defaultdict(list)
    evidence: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for tag in target_tags:
        if tag_draws[tag] < MIN_TAG_DRAWS:
            continue
        add_shape_evidence(components, evidence, tag, base_success, base_total, tag_success[tag], tag_draws[tag])
    scores = top_component_scores(components, SHAPE_EVENTS)
    return rounded_scores(scores), compact_evidence(evidence, "shape")


def add_shape_evidence(
    components: Dict[str, List[float]],
    evidence: Dict[str, List[Dict[str, Any]]],
    tag: str,
    base_success: Counter,
    base_total: int,
    tag_success: Counter,
    draws: int,
) -> None:
    for event in SHAPE_EVENTS:
        lift = smoothed_lift(tag_success[event], draws, base_success[event], base_total)
        if lift < MIN_SHAPE_LIFT:
            continue
        components[event].append(math.log(lift))
        evidence[event].append({"tag": tag, "lift": round(lift, 4), "draws": int(draws)})


def top_component_scores(components: Mapping[str, List[float]], keys: Iterable[str]) -> Dict[str, float]:
    scores = {}
    for key in keys:
        top_values = sorted(components.get(key, []), reverse=True)[:EVIDENCE_LIMIT]
        scores[key] = sum(top_values) / len(top_values) if top_values else 0.0
    return scores


def element_tail_lifts(history: Sequence[Dict[str, Any]], target: Mapping[str, Any]) -> tuple[Dict[int, float], Dict[str, List[Dict[str, Any]]]]:
    target_tags = set(element_tags(target))
    base_success = Counter()
    tag_success: Dict[str, Counter] = defaultdict(Counter)
    tag_draws: Counter = Counter()
    for record in history:
        tail_hits = same_tail_hits(extract_numbers(record))
        base_success.update(tail_hits)
        for tag in target_tags & set(element_tags(record)):
            tag_draws[tag] += 1
            tag_success[tag].update(tail_hits)
    return score_tail_events(target_tags, base_success, len(history), tag_success, tag_draws)


def same_tail_hits(numbers: Sequence[int]) -> List[int]:
    counts = Counter(number % TAIL_COUNT for number in numbers)
    return [tail for tail, count in counts.items() if count >= TAIL_HIT_MIN]


def score_tail_events(
    target_tags: Iterable[str],
    base_success: Counter,
    base_total: int,
    tag_success: Mapping[str, Counter],
    tag_draws: Counter,
) -> tuple[Dict[int, float], Dict[str, List[Dict[str, Any]]]]:
    scores = {tail: 0.0 for tail in range(TAIL_COUNT)}
    evidence: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for tag in target_tags:
        if tag_draws[tag] < MIN_TAG_DRAWS:
            continue
        add_tail_evidence(scores, evidence, tag, base_success, base_total, tag_success[tag], tag_draws[tag])
    return rounded_scores(scores), compact_evidence(evidence, "tail")


def add_tail_evidence(
    scores: Dict[int, float],
    evidence: Dict[str, List[Dict[str, Any]]],
    tag: str,
    base_success: Counter,
    base_total: int,
    tag_success: Counter,
    draws: int,
) -> None:
    for tail in range(TAIL_COUNT):
        lift = smoothed_lift(tag_success[tail], draws, base_success[tail], base_total)
        if lift < MIN_TAIL_LIFT:
            continue
        scores[tail] += math.log(lift)
        evidence[str(tail)].append({"tag": tag, "lift": round(lift, 4), "draws": int(draws)})


def rounded_scores(scores: Mapping[Any, float]) -> Dict[Any, float]:
    return {key: round(value, 6) for key, value in scores.items()}


def compact_evidence(evidence: Mapping[str, List[Dict[str, Any]]], prefix: str) -> Dict[str, List[Dict[str, Any]]]:
    output = {}
    for key, rows in evidence.items():
        ranked = sorted(rows, key=lambda row: (-float(row["lift"]), str(row["tag"])))
        output[f"{prefix}.{key}"] = ranked[:EVIDENCE_LIMIT]
    return output
