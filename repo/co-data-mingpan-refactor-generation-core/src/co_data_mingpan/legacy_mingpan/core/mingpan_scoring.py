#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scoring logic for mingpan lottery analysis."""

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
from typing import Any, Dict, List, Sequence, Tuple

from mingpan_data_utils import (
    AnalysisOptions,
    COLD_BONUS_CAP,
    COLD_NORMALIZER,
    EXHALE_STEMS,
    HOLD_BRANCHES,
    INHALE_STEMS,
    LONG_WINDOW,
    MID_WINDOW,
    MIN_DRIFT_LIFT_BONUS,
    NUMBER_MAX,
    NUMBER_MIN,
    RECENT_WINDOW,
    STREAK_BONUS_CAP,
    STREAK_NORMALIZER,
    STREAK_WINDOW,
    TAIL_COUNT,
    TOP_TAIL_COUNT,
    WEIGHTS,
    ZONE_SOFT_CAP,
    energy,
    extract_numbers,
    neighbor_candidates,
    number_counter,
    omission_map,
    records_with_numbers,
    recent,
    same_chart_records,
    same_mutagen_records,
    tail_counter,
    target_mutagens,
    zone,
)
from mingpan_meihua import MeihuaTailResult, empty_meihua_result, meihua_tail_analysis
from mingpan_theory import TheoryTailResult, empty_theory_result, theory_tail_analysis


@dataclass(frozen=True, kw_only=True)
class ScoreContext:
    history: List[Dict[str, Any]]
    target: Dict[str, Any]
    same_chart_freq: Counter
    same_mutagen_freq: Counter
    recent_freq: Counter
    mid_freq: Counter
    long_freq: Counter
    streak_freq: Counter
    omissions: Dict[int, int]
    tail_scores: Dict[int, float]
    primary_tails: List[int]
    drift_tails: List[int]
    theory_tail_scores: Dict[int, float]
    theory_evidence: Dict[str, List[Dict[str, Any]]]
    theory_tags: List[str]
    meihua_tail_scores: Dict[int, float]
    meihua_evidence: Dict[str, List[Dict[str, Any]]]
    meihua_tags: List[str]
    breathing_state: str
    same_chart_count: int
    same_mutagen_count: int
    star_tail_evidence: Dict[str, List[Dict[str, Any]]]


def tail_lift_table(history: Sequence[Dict[str, Any]]) -> Dict[str, Dict[int, Dict[str, float]]]:
    base_counts = tail_counter(history)
    base_total = sum(base_counts.values())
    if base_total <= 0:
        raise ValueError("历史数据没有可统计的开奖号码")
    star_counts: Dict[str, Counter] = defaultdict(Counter)
    for record in history:
        tails = [number % TAIL_COUNT for number in extract_numbers(record)]
        for star in target_mutagens(record):
            star_counts[star].update(tails)
    return build_lift_table(star_counts, base_counts, base_total)


def build_lift_table(star_counts: Dict[str, Counter], base_counts: Counter, base_total: int) -> Dict[str, Dict[int, Dict[str, float]]]:
    table: Dict[str, Dict[int, Dict[str, float]]] = {}
    for star, counts in star_counts.items():
        star_total = sum(counts.values())
        table[star] = {}
        for tail in range(TAIL_COUNT):
            base_rate = base_counts[tail] / base_total
            star_rate = counts[tail] / star_total if star_total else 0.0
            table[star][tail] = {"count": counts[tail], "lift": star_rate / base_rate}
    return table


def target_tail_analysis(history: Sequence[Dict[str, Any]], target: Dict[str, Any]) -> Tuple[Dict[int, float], Dict[str, List[Dict[str, Any]]]]:
    table = tail_lift_table(history)
    scores = {tail: 0.0 for tail in range(TAIL_COUNT)}
    evidence: Dict[str, List[Dict[str, Any]]] = {}
    for star in target_mutagens(target):
        if star not in table:
            continue
        for tail, item in table[star].items():
            scores[tail] += float(item["lift"])
        evidence[star] = top_star_tail_evidence(table[star])
    if not evidence:
        raise ValueError("目标四化星没有历史 lift 样本")
    return scores, evidence


def top_star_tail_evidence(table: Dict[int, Dict[str, float]]) -> List[Dict[str, Any]]:
    top_items = sorted(table.items(), key=lambda item: (-item[1]["lift"], item[0]))
    return [
        {"tail": tail, "lift": round(item["lift"], 4), "count": int(item["count"])}
        for tail, item in top_items[:TOP_TAIL_COUNT]
    ]


def breathing_state(record: Dict[str, Any]) -> str:
    daily = energy(record, "daily_energy")
    hourly = energy(record, "hourly_energy")
    if daily["branch"] in HOLD_BRANCHES or hourly["branch"] in HOLD_BRANCHES:
        return "hold"
    if daily["stem"] in EXHALE_STEMS or hourly["stem"] in EXHALE_STEMS:
        return "exhale"
    if daily["stem"] in INHALE_STEMS or hourly["stem"] in INHALE_STEMS:
        return "inhale"
    return "hold"


def build_context(history: Sequence[Dict[str, Any]], target: Dict[str, Any], options: AnalysisOptions) -> ScoreContext:
    known_history = records_with_numbers(history)
    same_chart = same_chart_records(known_history, target)
    same_mutagen = same_mutagen_records(known_history, target)
    tail_scores, evidence = target_tail_analysis(known_history, target)
    theory = build_theory_result(known_history, target, options)
    meihua = build_meihua_result(known_history, target, options)
    primary = [tail for tail, _ in sorted(tail_scores.items(), key=lambda item: (-item[1], item[0]))[:TOP_TAIL_COUNT]]
    return ScoreContext(
        history=list(known_history),
        target=target,
        same_chart_freq=number_counter(same_chart),
        same_mutagen_freq=number_counter(same_mutagen),
        recent_freq=number_counter(recent(known_history, RECENT_WINDOW)),
        mid_freq=number_counter(recent(known_history, MID_WINDOW)),
        long_freq=number_counter(recent(known_history, LONG_WINDOW)),
        streak_freq=number_counter(recent(known_history, STREAK_WINDOW)),
        omissions=omission_map(known_history),
        tail_scores=tail_scores,
        primary_tails=primary,
        drift_tails=[(tail + 1) % TAIL_COUNT for tail in primary],
        theory_tail_scores=theory.tail_scores,
        theory_evidence=theory.evidence,
        theory_tags=theory.tags,
        meihua_tail_scores=meihua.tail_scores,
        meihua_evidence=meihua.evidence,
        meihua_tags=meihua.tags,
        breathing_state=breathing_state(target),
        same_chart_count=len(same_chart),
        same_mutagen_count=len(same_mutagen),
        star_tail_evidence=evidence,
    )


def build_theory_result(
    history: Sequence[Dict[str, Any]],
    target: Dict[str, Any],
    options: AnalysisOptions,
) -> TheoryTailResult:
    if not options.use_theory:
        return empty_theory_result()
    return theory_tail_analysis(history, target)


def build_meihua_result(
    history: Sequence[Dict[str, Any]],
    target: Dict[str, Any],
    options: AnalysisOptions,
) -> MeihuaTailResult:
    if not options.use_meihua:
        return empty_meihua_result()
    return meihua_tail_analysis(history, target)


def score_number(number: int, ctx: ScoreContext) -> float:
    tail = number % TAIL_COUNT
    score = 0.0
    score += WEIGHTS["same_chart"] * math.log1p(ctx.same_chart_freq[number])
    score += WEIGHTS["same_mutagen"] * math.log1p(ctx.same_mutagen_freq[number])
    score += WEIGHTS["recent_hot"] * math.log1p(ctx.recent_freq[number])
    score += WEIGHTS["mid_hot"] * math.log1p(ctx.mid_freq[number])
    score += WEIGHTS["long_hot"] * math.log1p(ctx.long_freq[number])
    score += tail_score_bonus(tail, ctx)
    score += WEIGHTS["theory_tail"] * ctx.theory_tail_scores[tail]
    score += WEIGHTS["meihua_tail"] * ctx.meihua_tail_scores[tail]
    score += WEIGHTS["cold_rebound"] * min(ctx.omissions[number] / COLD_NORMALIZER, COLD_BONUS_CAP)
    score += WEIGHTS["hot_streak"] * min(ctx.streak_freq[number] / STREAK_NORMALIZER, STREAK_BONUS_CAP)
    return round(score, 6)


def tail_score_bonus(tail: int, ctx: ScoreContext) -> float:
    score = 0.0
    if tail in ctx.primary_tails:
        score += WEIGHTS["tail_pref"] * ctx.tail_scores[tail]
    if tail in ctx.drift_tails:
        source_tail = (tail - 1) % TAIL_COUNT
        score += WEIGHTS["tail_drift"] * max(MIN_DRIFT_LIFT_BONUS, ctx.tail_scores[source_tail])
    return score


def choose_pool(scores: Dict[int, float], ctx: ScoreContext, options: AnalysisOptions) -> Tuple[List[int], Dict[int, List[str]]]:
    ranked = [number for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
    core = ranked[:options.core_size]
    cold = max(range(NUMBER_MIN, NUMBER_MAX + 1), key=lambda number: ctx.omissions[number])
    hot = max(range(NUMBER_MIN, NUMBER_MAX + 1), key=lambda number: ctx.recent_freq[number])
    planned = [(number, "core") for number in core] + [(cold, "cold_defense"), (hot, "hot_defense")]
    planned += [(number, "neighbor") for number in neighbor_candidates(core, ctx.breathing_state)]
    return select_candidates(planned + [(number, "ranked") for number in ranked], options.pool_size)


def select_candidates(candidates: Sequence[Tuple[int, str]], pool_size: int) -> Tuple[List[int], Dict[int, List[str]]]:
    roles: Dict[int, List[str]] = defaultdict(list)
    selected: List[int] = []
    zone_counts: Counter = Counter()
    for number, role in candidates:
        if number in roles:
            roles[number].append(role)
            continue
        if len(selected) >= pool_size:
            break
        if zone_counts[zone(number)] >= ZONE_SOFT_CAP:
            continue
        selected.append(number)
        roles[number].append(role)
        zone_counts[zone(number)] += 1
    if len(selected) != pool_size:
        raise ValueError("15码池无法在分区约束下构建完成")
    return sorted(selected), dict(roles)
