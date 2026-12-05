#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evidence helpers for directional neighbor experiments."""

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


from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Set


def source_family(name: str) -> str:
    if name.startswith("local"):
        return "local"
    if name.startswith("pool"):
        return "pool"
    return "codex"


def directional_evidence(rows: Sequence[Any], sources: Mapping[str, Any], depth: int) -> List[Dict[str, Any]]:
    result = [source_directional_row(rows, name, depth) for name in sources]
    return sorted(result, key=lambda row: (-row["exact"], -row["near1"], row["source"]))


def source_directional_row(rows: Sequence[Any], name: str, depth: int) -> Dict[str, Any]:
    counts = defaultdict(int)
    total = misses = 0
    for row in rows:
        for number in row.sources[name][:depth]:
            total += 1
            exact = number in row.actual
            misses += int(not exact)
            add_direction_counts(counts, row.actual, number, exact)
    return compact_direction_row(name, counts, total, misses)


def add_direction_counts(counts: Dict[str, int], actual: Set[int], number: int, exact: bool) -> None:
    probes = {"up1": number + 1, "down1": number - 1, "up2": number + 2, "down2": number - 2}
    counts["exact"] += int(exact)
    for key, candidate in probes.items():
        matched = 1 <= candidate <= 80 and candidate in actual
        counts[key] += int(matched)
        counts[f"miss_{key}"] += int(not exact and matched)
    counts["near1"] += int(exact or counts_delta(actual, number, (-1, 1)))
    counts["near2"] += int(exact or counts_delta(actual, number, (-2, -1, 1, 2)))


def counts_delta(actual: Set[int], number: int, offsets: Sequence[int]) -> bool:
    return any(1 <= number + offset <= 80 and number + offset in actual for offset in offsets)


def compact_direction_row(name: str, counts: Mapping[str, int], total: int, misses: int) -> Dict[str, Any]:
    fields = ("exact", "up1", "down1", "up2", "down2", "near1", "near2")
    row = {"source": name, "family": source_family(name), "total": total}
    row.update({field: round(counts[field] / total, 4) for field in fields})
    row["miss_up1"] = round(counts["miss_up1"] / misses, 4) if misses else 0.0
    row["miss_down1"] = round(counts["miss_down1"] / misses, 4) if misses else 0.0
    return row
