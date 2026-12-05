#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Markdown report for mingpan pair pool10 fusion."""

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


from typing import Any, Mapping, Sequence


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Mingpan Pair Pool10 Fusion", "", f"- scope: {report['scope']}", f"- split: {report['split']}", ""]
    lines += [f"- metric_note: {report['metric_note']}", ""]
    append_current(lines, report["current"])
    append_baseline(lines, report["baseline"])
    append_pair(lines, report["pair_overlap"])
    append_selected(lines, report["strict_fusion_selected"])
    append_refs(lines, report["validation_reference_top"])
    return "\n".join(lines) + "\n"


def append_current(lines: list[str], current: Mapping[str, Any]) -> None:
    lines += ["## Current Pool10", ""]
    for name, nums in current.items():
        lines.append(f"- {name}: {join(nums)}")
    lines.append("")


def append_baseline(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Same-Scope Baselines", "", "| name | cal avg/ge5/ge4/zero/min | val avg/ge5/ge4/zero/min |", "|---|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {short(row['cal'])} | {short(row['val'])} |")
    lines.append("")


def append_pair(lines: list[str], row: Mapping[str, Any]) -> None:
    pair = row["old_vs_expanded_pool10_selected"]
    lines += ["## Pair Complement And Upper Bound", "", "| split | overlap | union_size | old | expanded | union_pool | best_two_oracle | fixed10_union_oracle | old_only | expanded_only |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("cal", "val"):
        lines.append(pair_line(name, pair[name]))
    lines.append("")
    lines.append(f"- val overlap size distribution: {pair['val']['overlap_size_exact']}")
    lines.append("")


def pair_line(name: str, row: Mapping[str, Any]) -> str:
    return f"| {name} | {row['avg_overlap']} | {row['avg_union_size']} | {short(row['old'])} | {short(row['expanded'])} | {short(row['union_pool'])} | {short(row['best_of_two_oracle'])} | {short(row['fixed10_from_union_oracle'])} | {short(row['old_only_hits'])} | {short(row['expanded_only_hits'])} |"


def append_selected(lines: list[str], rows: Mapping[str, Any]) -> None:
    lines += ["## Strict Fusion Selection", "", "| selected | kind | source | params | cal avg/ge5/ge4/zero/min | val avg/ge5/ge4/zero/min |", "|---|---|---|---|---:|---:|"]
    for name, row in rows.items():
        lines.append(f"| {name} | {row['kind']} | {row['expanded_source']} | {row['params']} | {short(row['cal'])} | {short(row['val'])} |")
    lines.append("")


def append_refs(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Validation Reference Top", "", "| rank | kind | source | params | cal avg/ge5/ge4/zero/min | val avg/ge5/ge4/zero/min |", "|---:|---|---|---|---:|---:|"]
    for index, row in enumerate(rows, 1):
        lines.append(f"| {index} | {row['kind']} | {row['expanded_source']} | {row['params']} | {short(row['cal'])} | {short(row['val'])} |")
    lines.append("")


def short(row: Mapping[str, Any]) -> str:
    return f"{row['avg']}/{row['ge5']}/{row['ge4']}/{row['zero']}/{row['min']}"


def join(values: Sequence[int]) -> str:
    return "-".join(str(value) for value in values)
