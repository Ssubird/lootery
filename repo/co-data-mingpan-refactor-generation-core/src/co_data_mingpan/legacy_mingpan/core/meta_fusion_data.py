#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data access helpers for report-only meta-fusion experiments."""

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


import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

from mingpan_data_utils import NUMBER_MAX, NUMBER_MIN, extract_numbers, sort_records
from mingpan_meihua import attach_meihua_tags, meihua_tail_analysis
from mingpan_scoring import target_tail_analysis
from mingpan_theory import attach_theory_tags, theory_tail_analysis


PROJECT_ROOT = Path(__file__).resolve().parents[4]
PICK_SOURCES = (
    "ming_pick", "stage1_pick", "single_entropy", "single_robust",
    "bridge_meta", "bridge_mean", "direct_recent", "direct_fusion",
    "alloc_reco", "alloc_target20", "alloc_target3", "pool_quant",
)
POOL_SOURCES = (
    "ming_pool", "stage1_pool", "pool_quant", "pool_slots", "pool_cold",
    "pool_super", "alloc_target20", "alloc_target3",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def has_numbers(row: Mapping[str, Any]) -> bool:
    return bool(row.get("numbers"))


def merge_by_period(rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    merged: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        period = str(row.get("period", ""))
        if not period:
            raise ValueError(f"record missing period: {row}")
        merged[period] = dict(row)
    return sort_records(list(merged.values()))


def context_lite_records() -> List[Dict[str, Any]]:
    full_lite = read_json(PROJECT_ROOT / "data/full/keno8_charts_lite.json")
    predict = read_json(PROJECT_ROOT / "data/predict/keno8_predict_data.json")
    rows = merge_by_period([*full_lite, *predict])
    return [row for row in rows if has_numbers(row)]


def context_full_records() -> List[Dict[str, Any]]:
    full = read_json(PROJECT_ROOT / "data/full/keno8_charts_full.json")
    interim = read_json(PROJECT_ROOT / "data/interim/keno8_charts.json")
    return merge_by_period([*full, *interim])


def rows_by_period(payload: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    rows = payload.get("rows") or payload.get("period_rows") or payload.get("entries")
    if not isinstance(rows, list):
        raise ValueError("report missing rows/period_rows/entries")
    return {str(row["period"]): row for row in rows}


def unique(numbers: Iterable[int]) -> List[int]:
    result: List[int] = []
    seen: Set[int] = set()
    for value in numbers:
        number = int(value)
        if number in seen:
            continue
        seen.add(number)
        result.append(number)
    return result


def hit_count(numbers: Iterable[int], actual: Set[int]) -> int:
    return len(set(unique(numbers)) & actual)


def load_stage2_root(value: str | None) -> Path:
    raw = value or os.environ.get("STAGE2_ROOT")
    if not raw:
        raise ValueError("provide --stage2-root or STAGE2_ROOT")
    root = Path(raw)
    if not root.exists():
        raise FileNotFoundError(root)
    return root


def load_reports(stage2_root: Path) -> Dict[str, Any]:
    return {
        "ming": rows_by_period(read_json(PROJECT_ROOT / "reports/mingpan_last180/keno8_validation.json")),
        "stage1": rows_by_period(read_json(stage2_root / "reports/report_strategy_stage1_200.json")),
        "pool": rows_by_period(read_json(stage2_root / "reports/report_stage2_pool15_mix_100.json")),
        "single": rows_by_period(read_json(stage2_root / "reports/report_stage2_single_pick_100.json")),
        "bridge": rows_by_period(read_json(stage2_root / "reports/report_stage2_bridge_fusion_100.json")),
        "direct": rows_by_period(read_json(stage2_root / "reports/report_stage2_direct5_arbiter_100.json")),
        "alloc": rows_by_period(read_json(stage2_root / "reports/report_stage2_ticket_allocator_dual_100.json")),
    }


def source_numbers(data: Mapping[str, Any], period: str, name: str) -> List[int]:
    if name == "ming_pick":
        return unique(data["ming"][period]["pick5"])
    if name == "ming_pool":
        return unique(data["ming"][period]["pool15"])
    if name == "stage1_pick":
        return unique(data["stage1"][period]["scheme_single"])
    if name == "stage1_pool":
        return unique(data["stage1"][period]["pool15"])
    return unique(nested_source_numbers(data, period, name))


def nested_source_numbers(data: Mapping[str, Any], period: str, name: str) -> List[int]:
    table = {
        "single_entropy": ("single", "single_entropy_gate", "numbers"),
        "single_robust": ("single", "single_robust_entropy_gate", "numbers"),
        "bridge_meta": ("bridge", "bridge_fusion_meta_gate", "numbers"),
        "bridge_mean": ("bridge", "bridge_fusion_mean", "numbers"),
        "direct_recent": ("direct", "recent_regime_fusion", "numbers"),
        "direct_fusion": ("direct", "fusion_direct5", "numbers"),
        "pool_quant": ("pool", "pool15_quant_mix", "numbers"),
        "pool_slots": ("pool", "pool15_quant_slots_mix", "numbers"),
        "pool_cold": ("pool", "cold_skip_pool15", "numbers"),
        "pool_super": ("pool", "pool15_super_mix", "numbers"),
    }
    if name in table:
        section, key, field = table[name]
        return data[section][period][key][field]
    return allocator_numbers(data["alloc"][period], name)


def allocator_numbers(row: Mapping[str, Any], name: str) -> List[int]:
    if name == "alloc_reco":
        return row["recommended"]["tickets"]["main"]
    if name == "alloc_target20":
        return row["recommended_target20"]["dan"] + row["recommended_target20"]["tuo"]
    if name == "alloc_target3":
        return row["recommended_target3"]["dan"] + row["recommended_target3"]["tuo"]
    raise KeyError(name)


def build_actuals() -> Dict[str, Set[int]]:
    rows = context_lite_records()
    return {str(row["period"]): set(extract_numbers(row)) for row in rows}


def build_tail_contexts(periods: Sequence[str]) -> Dict[str, Dict[str, Set[int]]]:
    lite = context_lite_records()
    full = context_full_records()
    tagged = attach_meihua_tags(attach_theory_tags(lite, full))
    wanted = set(periods)
    contexts: Dict[str, Dict[str, Set[int]]] = {}
    for index, target in enumerate(tagged):
        period = str(target["period"])
        if period in wanted and extract_numbers(target):
            contexts[period] = tail_context(tagged[:index], target)
    return contexts


def tail_context(history: Sequence[Dict[str, Any]], target: Dict[str, Any]) -> Dict[str, Set[int]]:
    ziwei_scores, _ = target_tail_analysis(history, target)
    theory = theory_tail_analysis(history, target)
    meihua = meihua_tail_analysis(history, target)
    return {
        "ziwei": top_tails(ziwei_scores, 3),
        "theory": positive_tails(theory.tail_scores),
        "meihua": positive_tails(meihua.tail_scores),
    }


def top_tails(scores: Mapping[int, float], size: int) -> Set[int]:
    items = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return {int(tail) for tail, _ in items[:size]}


def positive_tails(scores: Mapping[int, float]) -> Set[int]:
    return {int(tail) for tail, score in scores.items() if score > 0}


def recent_stats(actuals: Mapping[str, Set[int]], periods: Sequence[str]) -> tuple[Counter, Dict[int, int]]:
    counts: Counter = Counter()
    last_seen = {number: len(periods) + 1 for number in range(NUMBER_MIN, NUMBER_MAX + 1)}
    for distance, period in enumerate(reversed(periods), start=1):
        for number in actuals[period]:
            counts[number] += 1
            last_seen[number] = min(last_seen[number], distance)
    return counts, last_seen


def aligned_periods(data: Mapping[str, Any], sources: Sequence[str]) -> List[str]:
    periods = set(data["ming"])
    for source in sources:
        periods &= {period for period in periods if can_read_source(data, period, source)}
    return sorted(periods, key=int)


def can_read_source(data: Mapping[str, Any], period: str, source: str) -> bool:
    try:
        return bool(source_numbers(data, period, source))
    except KeyError:
        return False
