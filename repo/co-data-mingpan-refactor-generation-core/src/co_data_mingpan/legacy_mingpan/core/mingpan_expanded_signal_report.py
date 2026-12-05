#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Markdown report for expanded mingpan signal fusion."""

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
    lines = ["# Keno8 Mingpan Expanded Signal Fusion", "", f"- scope: {report['scope']}", f"- split: {report['split']}", ""]
    append_current(lines, report["current"])
    append_notes(lines, report["signal_notes"])
    append_benchmarks(lines, report["previous_benchmarks"])
    append_selected(lines, report["selected"])
    append_refs(lines, report["top_pool10_validation_refs"])
    append_dantuo(lines, report["dantuo_by_cost"])
    append_selected_dantuo(lines, report["selected_dantuo"])
    return "\n".join(lines) + "\n"


def append_current(lines: list[str], current: Mapping[str, Any]) -> None:
    lines += ["## Current Expanded Mingpan", "", f"- pool10: {join(current['pool10'])}", f"- pool12: {join(current['pool12'])}", "", "| profile | notes | cost | dan | tuo |", "|---|---:|---:|---|---|"]
    for name, row in current["dantuo"].items():
        lines.append(f"| {name} | {row['notes']} | {row['cost']} | {join(row['dan'])} | {join(row['tuo'])} |")
    lines.append("")


def append_notes(lines: list[str], rows: Sequence[str]) -> None:
    lines += ["## Added Signals", ""]
    lines.extend(f"- {row}" for row in rows)
    lines.append("")


def append_benchmarks(lines: list[str], row: Mapping[str, Any]) -> None:
    lines += ["## Previous Benchmarks", "", f"- previous_pool10 val: {short_pool(row['previous_pool10']['val'])}", f"- previous_30_yuan val: {short_money(row['previous_30_yuan']['val'])}", f"- previous_30_yuan_hedge val: {short_money(row['previous_30_yuan_hedge']['val'])}", f"- previous_cap56 val: {short_money(row['previous_cap56']['val'])}", ""]


def append_selected(lines: list[str], selected: Mapping[str, Any]) -> None:
    lines += ["## Strict Pool Selection", "", "| profile | config | cal10 avg/ge5/ge4 | val10 avg/ge5/ge4 | val12 avg/ge5/ge4 |", "|---|---|---:|---:|---:|"]
    for name, row in selected.items():
        lines.append(f"| {name} | {compact_config(row['config'])} | {short_pool(row['cal']['10'])} | {short_pool(row['val']['10'])} | {short_pool(row['val']['12'])} |")
    lines.append("")


def append_refs(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Validation Pool10 Reference Top", "", "| rank | config | cal10 avg/ge5/ge4 | val10 avg/ge5/ge4 | val12 avg/ge5/ge4 |", "|---:|---|---:|---:|---:|"]
    for index, row in enumerate(rows, 1):
        lines.append(f"| {index} | {compact_config(row['config'])} | {short_pool(row['cal']['10'])} | {short_pool(row['val']['10'])} | {short_pool(row['val']['12'])} |")
    lines.append("")


def append_dantuo(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Dantuo By Cost For Selected Pool10 Config", "", "| notes | cost | shape | cal avg/ge5/ge4/roi | val avg/ge5/ge4/roi |", "|---:|---:|---|---:|---:|"]
    for row in rows:
        struct = row["structure"]
        shape = f"{struct['dan_count']}d{struct['tuo_count']}t@{struct['top_n']}"
        lines.append(f"| {row['notes']} | {row['cost']} | {shape} | {short_money(row['cal'])} | {short_money(row['val'])} |")
    lines.append("")


def append_selected_dantuo(lines: list[str], rows: Mapping[str, Any]) -> None:
    lines += ["## Selected Dantuo Turnpoints", "", "| profile | notes | cost | cal avg/ge5/ge4/roi | val avg/ge5/ge4/roi |", "|---|---:|---:|---:|---:|"]
    for name, row in rows.items():
        lines.append(f"| {name} | {row['notes']} | {row['cost']} | {short_money(row['cal'])} | {short_money(row['val'])} |")
    lines.append("")


def compact_config(row: Mapping[str, Any]) -> str:
    keys = ("profile", "mode", "offset", "tail", "run", "depth")
    return ", ".join(f"{key}={row[key]}" for key in keys)


def short_pool(row: Mapping[str, Any]) -> str:
    return f"{row['avg']}/{row['ge5']}/{row['ge4']}"


def short_money(row: Mapping[str, Any]) -> str:
    return f"{row['avg']}/{row['ge5']}/{row['ge4']}/{row['roi']}"


def join(values: Sequence[int]) -> str:
    return "-".join(str(value) for value in values)
