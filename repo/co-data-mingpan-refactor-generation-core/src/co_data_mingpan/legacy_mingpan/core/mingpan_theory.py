#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Theory-rule extraction and lift scoring for full mingpan charts."""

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
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from mingpan_data_utils import TAIL_COUNT, extract_numbers


THEORY_TAG_FIELD = "theory_tags"
MUTAGEN_TYPES = ("lu", "quan", "ke", "ji")
LUCKY_MUTAGENS = {"lu", "quan", "ke"}
SOFT_TYPES = {"soft", "lucun", "tianma", "helper"}
TOUGH_TYPES = {"tough"}
EMPTY_STARS = {"地空", "天空", "旬空", "空亡", "截路"}
HIGH_BRIGHTNESS = {"庙", "旺"}
LOW_BRIGHTNESS = {"陷", "不"}
THEORY_MIN_DRAWS = 30
THEORY_MIN_LIFT = 1.10
THEORY_EVIDENCE_LIMIT = 5


@dataclass(frozen=True, kw_only=True)
class TheoryTailResult:
    tags: List[str]
    tail_scores: Dict[int, float]
    evidence: Dict[str, List[Dict[str, Any]]]


def empty_theory_result() -> TheoryTailResult:
    return TheoryTailResult(
        tags=[],
        tail_scores={tail: 0.0 for tail in range(TAIL_COUNT)},
        evidence={},
    )


def attach_theory_tags(
    records: Sequence[Dict[str, Any]],
    full_records: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    full_tags = {str(record["period"]): chart_tags(record) for record in full_records}
    tagged_records: List[Dict[str, Any]] = []
    for record in records:
        period = str(record.get("period", ""))
        if period not in full_tags:
            raise ValueError(f"missing full mingpan theory tags for period {period}")
        tagged = dict(record)
        tagged[THEORY_TAG_FIELD] = full_tags[period]
        tagged_records.append(tagged)
    return tagged_records


def chart_tags(record: Mapping[str, Any]) -> Tuple[str, ...]:
    palaces = required_palaces(record)
    tags = set()
    for scope in ("daily", "hourly"):
        flow = required_flow(record, scope)
        typed = mutagen_map(flow, scope)
        locations = {kind: star_palace_index(palaces, star) for kind, star in typed.items()}
        add_mutagen_tags(tags, palaces, scope, typed, locations)
        add_mutagen_pair_tags(tags, scope, locations)
        add_flow_star_tags(tags, palaces, flow, scope)
    return tuple(sorted(tags))


def mutagen_map(flow: Mapping[str, Any], scope: str) -> Dict[str, str]:
    values = required_list(flow.get("mutagen"), f"{scope}.mutagen")
    if len(values) != len(MUTAGEN_TYPES):
        raise ValueError(f"{scope}.mutagen must contain lu, quan, ke, ji stars")
    return dict(zip(MUTAGEN_TYPES, values))


def theory_tail_analysis(
    history: Sequence[Dict[str, Any]],
    target: Dict[str, Any],
) -> TheoryTailResult:
    target_tags = record_tags(target)
    base_counts = Counter()
    tag_counts: Dict[str, Counter] = defaultdict(Counter)
    tag_draws: Counter = Counter()
    for record in history:
        tails = [number % TAIL_COUNT for number in extract_numbers(record)]
        base_counts.update(tails)
        for tag in set(target_tags).intersection(record_tags(record)):
            tag_draws[tag] += 1
            tag_counts[tag].update(tails)
    if not base_counts:
        raise ValueError("history has no numbers for theory lift")
    return build_theory_tail_result(target_tags, base_counts, tag_counts, tag_draws)


def record_tags(record: Mapping[str, Any]) -> Tuple[str, ...]:
    tags = record.get(THEORY_TAG_FIELD)
    if not isinstance(tags, (list, tuple)) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError(f"period {record.get('period')} missing valid {THEORY_TAG_FIELD}")
    return tuple(tags)


def required_palaces(record: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    astrolabe = record.get("astrolabe")
    if not isinstance(astrolabe, Mapping):
        raise ValueError("full mingpan record missing astrolabe")
    return required_list(astrolabe.get("palaces"), "astrolabe.palaces")


def required_flow(record: Mapping[str, Any], scope: str) -> Mapping[str, Any]:
    horoscope = record.get("horoscope")
    if not isinstance(horoscope, Mapping):
        raise ValueError("full mingpan record missing horoscope")
    flow = horoscope.get(scope)
    if not isinstance(flow, Mapping):
        raise ValueError(f"full mingpan record missing horoscope.{scope}")
    return flow


def required_list(value: Any, label: str) -> List[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list")
    return value


def all_stars(palace: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    stars: List[Mapping[str, Any]] = []
    for key in ("majorStars", "minorStars", "adjectiveStars"):
        stars.extend(required_list(palace.get(key), f"palace.{key}"))
    return stars


def star_palace_index(palaces: Sequence[Mapping[str, Any]], star_name: str) -> int:
    for palace in palaces:
        for star in all_stars(palace):
            if star.get("name") == star_name:
                return int(palace["index"])
    raise ValueError(f"mutagen star not found in full chart: {star_name}")


def add_mutagen_tags(
    tags: set[str],
    palaces: Sequence[Mapping[str, Any]],
    scope: str,
    typed: Mapping[str, str],
    locations: Mapping[str, int],
) -> None:
    for kind, star in typed.items():
        prefix = f"{scope}.{kind}"
        tags.add(f"{prefix}.star:{star}")
        add_palace_tags(tags, prefix, palaces[locations[kind]])


def add_mutagen_pair_tags(tags: set[str], scope: str, locations: Mapping[str, int]) -> None:
    kinds = list(locations)
    for left_index, left in enumerate(kinds):
        for right in kinds[left_index + 1:]:
            left_location = locations[left]
            right_location = locations[right]
            prefix = f"{scope}.{left}_{right}"
            if left_location == right_location:
                tags.add(f"{prefix}.same")
            if right_location in triad_indices(left_location):
                tags.add(f"{prefix}.triad")
            if (left_location + 6) % 12 == right_location:
                tags.add(f"{prefix}.opposite")
    add_sanqi_tag(tags, scope, locations)


def add_sanqi_tag(tags: set[str], scope: str, locations: Mapping[str, int]) -> None:
    lucky_locations = [locations[kind] for kind in LUCKY_MUTAGENS]
    if all(location in triad_indices(lucky_locations[0]) for location in lucky_locations):
        tags.add(f"{scope}.sanqi.triad")


def add_flow_star_tags(
    tags: set[str],
    palaces: Sequence[Mapping[str, Any]],
    flow: Mapping[str, Any],
    scope: str,
) -> None:
    locations = flow_star_locations(flow, palaces)
    for lucun_index in locations.get("lucun", []):
        for tianma_index in locations.get("tianma", []):
            if lucun_index == tianma_index:
                tags.add(f"{scope}.lucun_tianma.same")
            if tianma_index in triad_indices(lucun_index):
                tags.add(f"{scope}.lucun_tianma.triad")
    for key in ("lucun", "tianma"):
        for palace_index in locations.get(key, []):
            add_palace_tags(tags, f"{scope}.{key}", palaces[palace_index])


def flow_star_locations(
    flow: Mapping[str, Any],
    palaces: Sequence[Mapping[str, Any]],
) -> Dict[str, List[int]]:
    palace_names = required_list(flow.get("palaceNames"), "flow.palaceNames")
    star_groups = required_list(flow.get("stars"), "flow.stars")
    index_by_name = {str(palace["name"]): int(palace["index"]) for palace in palaces}
    locations: Dict[str, List[int]] = defaultdict(list)
    for flow_index, star_group in enumerate(star_groups):
        palace_index = index_by_name[str(palace_names[flow_index])]
        for star in required_list(star_group, "flow.stars[]"):
            locations[str(star.get("type"))].append(palace_index)
            locations[str(star.get("name"))].append(palace_index)
    return locations


def add_palace_tags(tags: set[str], prefix: str, palace: Mapping[str, Any]) -> None:
    soft, tough, empty, high, low = palace_quality(palace)
    tags.add(f"{prefix}.palace:{palace['name']}")
    tags.add(f"{prefix}.branch:{palace['earthlyBranch']}")
    if high > low:
        tags.add(f"{prefix}.bright.high")
    if low > high:
        tags.add(f"{prefix}.bright.low")
    if soft > tough:
        tags.add(f"{prefix}.soft_gt_tough")
    if tough > soft:
        tags.add(f"{prefix}.tough_gt_soft")
    if empty:
        tags.add(f"{prefix}.empty")


def palace_quality(palace: Mapping[str, Any]) -> Tuple[int, int, int, int, int]:
    stars = all_stars(palace)
    soft = sum(1 for star in stars if star.get("type") in SOFT_TYPES)
    tough = sum(1 for star in stars if star.get("type") in TOUGH_TYPES)
    empty = sum(1 for star in stars if star.get("name") in EMPTY_STARS)
    major_stars = required_list(palace.get("majorStars"), "palace.majorStars")
    high = sum(1 for star in major_stars if star.get("brightness") in HIGH_BRIGHTNESS)
    low = sum(1 for star in major_stars if star.get("brightness") in LOW_BRIGHTNESS)
    return soft, tough, empty, high, low


def triad_indices(index: int) -> set[int]:
    return {index, (index + 4) % 12, (index + 8) % 12, (index + 6) % 12}


def build_theory_tail_result(
    target_tags: Sequence[str],
    base_counts: Counter,
    tag_counts: Mapping[str, Counter],
    tag_draws: Counter,
) -> TheoryTailResult:
    scores = {tail: 0.0 for tail in range(TAIL_COUNT)}
    evidence: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    base_total = sum(base_counts.values())
    for tag in target_tags:
        if tag_draws[tag] < THEORY_MIN_DRAWS:
            continue
        add_tag_lifts(scores, evidence, tag, base_counts, base_total, tag_counts[tag], tag_draws[tag])
    return TheoryTailResult(
        tags=list(target_tags),
        tail_scores={tail: round(value, 6) for tail, value in scores.items()},
        evidence=compact_evidence(evidence),
    )


def add_tag_lifts(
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
        if lift < THEORY_MIN_LIFT:
            continue
        component = math.log(lift)
        scores[tail] += component
        evidence[str(tail)].append({"tag": tag, "lift": round(lift, 4), "draws": int(draws)})


def lift_ratio(tag_count: int, tag_total: int, base_count: int, base_total: int) -> float:
    if tag_total <= 0 or base_count <= 0 or base_total <= 0:
        raise ValueError("invalid lift denominator in theory tail analysis")
    return (tag_count / tag_total) / (base_count / base_total)


def compact_evidence(evidence: Mapping[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    compacted: Dict[str, List[Dict[str, Any]]] = {}
    for tail, rows in evidence.items():
        sorted_rows = sorted(rows, key=lambda row: (-float(row["lift"]), str(row["tag"])))
        compacted[tail] = sorted_rows[:THEORY_EVIDENCE_LIMIT]
    return compacted
