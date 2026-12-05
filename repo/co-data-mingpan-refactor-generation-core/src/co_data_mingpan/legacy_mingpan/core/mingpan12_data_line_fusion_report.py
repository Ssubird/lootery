#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Markdown report for mingpan12 and data-line fusion."""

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
    lines = ["# Keno8 Mingpan12 Data-Line Fusion", "", f"- scope: {report['scope']}", f"- split: {report['split']}", f"- data_line: {report['data_line']}", ""]
    lines += ["- metric_format: avg/ge5/ge4/zero/min", ""]
    append_current(lines, report["current"])
    append_baselines(lines, report["baselines"])
    append_overlap(lines, report["overlap_upper"])
    append_selected(lines, report["strict_fusion_selected"])
    append_refs(lines, report["validation_reference_top"])
    return "\n".join(lines) + "\n"


def append_current(lines: list[str], current: Mapping[str, Sequence[int]]) -> None:
    lines += ["## Current Pools", ""]
    for name, nums in current.items():
        lines.append(f"- {name}: {join(nums)}")
    lines.append("")


def append_baselines(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Same-Scope Baselines", "", "| name | size | cal avg/ge5/ge4/zero/min | val avg/ge5/ge4/zero/min |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['size']} | {short(row['cal'])} | {short(row['val'])} |")
    lines.append("")


def append_overlap(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Overlap And Upper Bound", "", "| pair | split | overlap | union_size | left | right | union_pool | fixed12_oracle | left_only | right_only |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        for split in ("cal", "val"):
            metric = row[split]
            lines.append(f"| {row['pair']} | {split} | {metric['avg_overlap']} | {metric['avg_union_size']} | {short(metric['left'])} | {short(metric['right'])} | {short(metric['union_pool'])} | {short(metric['fixed12_union_oracle'])} | {short(metric['left_only'])} | {short(metric['right_only'])} |")
    lines.append("")


def append_selected(lines: list[str], rows: Mapping[str, Any]) -> None:
    lines += ["## Strict Fusion Selection", "", "| selected | config | cal10 | val10 | cal12 | val12 |", "|---|---|---:|---:|---:|---:|"]
    for name, row in rows.items():
        lines.append(f"| {name} | {row['config']} | {short(row['cal']['pool10'])} | {short(row['val']['pool10'])} | {short(row['cal']['pool12'])} | {short(row['val']['pool12'])} |")
    lines.append("")


def append_refs(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Validation Reference Top", "", "| rank | config | cal12 | val12 | val10 |", "|---:|---|---:|---:|---:|"]
    for index, row in enumerate(rows, 1):
        lines.append(f"| {index} | {row['config']} | {short(row['cal']['pool12'])} | {short(row['val']['pool12'])} | {short(row['val']['pool10'])} |")
    lines.append("")


def short(row: Mapping[str, Any]) -> str:
    return f"{row['avg']}/{row['ge5']}/{row['ge4']}/{row['zero']}/{row['min']}"


def join(values: Sequence[int]) -> str:
    return "-".join(str(value) for value in values)
