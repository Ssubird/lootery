#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Public orchestration API for mingpan lottery analysis."""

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


from typing import Any, Dict, Sequence

from mingpan_data_utils import (
    AnalysisOptions,
    BACKUP_SIZE,
    DEFAULT_POOL_SIZE,
    MIN_SAME_CHART_SAMPLES,
    NUMBER_MAX,
    NUMBER_MIN,
    energy,
    extract_numbers,
    records_with_numbers,
    sort_records,
    split_records,
    zone,
)
from mingpan_combos import build_play_suggestions, evaluate_play_hits
from mingpan_reporting import format_markdown, number_reasons, structure_summary
from mingpan_scoring import build_context, choose_pool, score_number


def analyze_target(history: Sequence[Dict[str, Any]], target: Dict[str, Any], options: AnalysisOptions) -> Dict[str, Any]:
    ctx = build_context(history, target, options)
    scores = {number: score_number(number, ctx) for number in range(NUMBER_MIN, NUMBER_MAX + 1)}
    pool, roles = choose_pool(scores, ctx, options)
    ranked = [number for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
    core = ranked[:options.core_size]
    backup = [number for number in ranked if number not in pool][:BACKUP_SIZE]
    actual = set(extract_numbers(target))
    play_suggestions = build_play_suggestions(
        ranked=ranked,
        pool=pool,
        primary_tails=ctx.primary_tails,
        drift_tails=ctx.drift_tails,
    )
    return {
        "game": options.game,
        "target": target_summary(target),
        "history_count": len(records_with_numbers(history)),
        "same_chart_count": ctx.same_chart_count,
        "same_mutagen_count": ctx.same_mutagen_count,
        "same_chart_insufficient": ctx.same_chart_count < MIN_SAME_CHART_SAMPLES,
        "breathing_state": ctx.breathing_state,
        "tail_analysis": tail_summary(ctx),
        "theory_analysis": theory_summary(ctx),
        "meihua_analysis": meihua_summary(ctx),
        "core_numbers": core,
        "play_suggestions": play_suggestions,
        "pool15": pool,
        "backup_pool": backup,
        "structure": structure_summary(pool),
        "number_reasons": {str(number): number_reasons(number, ctx, roles) for number in pool},
        "top_ranked": [{"number": number, "score": scores[number]} for number in ranked[:DEFAULT_POOL_SIZE + BACKUP_SIZE]],
        "actual_hits": sorted(actual & set(pool)) if actual else [],
        "core_hits": sorted(actual & set(core)) if actual else [],
        "play_hits": evaluate_play_hits(play_suggestions, actual) if actual else {},
    }


def target_summary(target: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "period": target.get("period"),
        "date": target.get("date"),
        "chineseDate": target.get("chineseDate"),
        "daily_energy": energy(target, "daily_energy"),
        "hourly_energy": energy(target, "hourly_energy"),
    }


def tail_summary(ctx: Any) -> Dict[str, Any]:
    return {
        "primary_tails": ctx.primary_tails,
        "drift_tails": ctx.drift_tails,
        "drift_ratio": "20%-30%",
        "tail_scores": {str(k): round(v, 4) for k, v in sorted(ctx.tail_scores.items())},
        "star_tail_evidence": ctx.star_tail_evidence,
    }


def theory_summary(ctx: Any) -> Dict[str, Any]:
    return {
        "tag_count": len(ctx.theory_tags),
        "tail_scores": {str(k): round(v, 4) for k, v in sorted(ctx.theory_tail_scores.items())},
        "evidence": ctx.theory_evidence,
    }


def meihua_summary(ctx: Any) -> Dict[str, Any]:
    return {
        "tag_count": len(ctx.meihua_tags),
        "tail_scores": {str(k): round(v, 4) for k, v in sorted(ctx.meihua_tail_scores.items())},
        "evidence": ctx.meihua_evidence,
    }


def analyze_records(records: Sequence[Dict[str, Any]], options: AnalysisOptions) -> Dict[str, Any]:
    history, target = split_records(records, options.target_index)
    return analyze_target(history, target, options)


__all__ = [
    "AnalysisOptions",
    "analyze_records",
    "analyze_target",
    "extract_numbers",
    "format_markdown",
    "sort_records",
    "zone",
]
