#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Markdown report for mingpan dantuo elbow search."""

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


from typing import Any, Mapping, Sequence


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Mingpan Dantuo Elbow Search", "", f"- scope: {report['scope']}", f"- split: {report['split']}", f"- preselected_configs: {report['preselected_configs']}", ""]
    append_turnpoints(lines, report)
    append_pool(lines, report["pool_size_strict"])
    append_dantuo(lines, report["dantuo_strict_by_notes"])
    append_pareto(lines, report["dantuo_pareto_validation"])
    return "\n".join(lines) + "\n"


def append_turnpoints(lines: list[str], report: Mapping[str, Any]) -> None:
    lines += ["## Selected Turnpoints", "", "| profile | notes | cost | nums | dan | tuo | cal avg/ge5/ge4/roi | val avg/ge5/ge4/roi |", "|---|---:|---:|---:|---|---|---:|---:|"]
    for name, row in report["selected_turnpoints"].items():
        current = report["current"][name]
        lines.append(f"| {name} | {current['notes']} | {current['cost']} | {current['numbers']} | {join(current['dan'])} | {join(current['tuo'])} | {short(row['cal'])} | {short(row['val'])} |")
    lines.append("")


def append_pool(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Pool Compression Strict 120->60", "", "| pool_size | cal avg/ge5/ge4 | val avg/ge5/ge4 |", "|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['pool_size']} | {short_pool(row['cal'])} | {short_pool(row['val'])} |")
    lines.append("")


def append_dantuo(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Dantuo Strict By Cost", "", "| notes | cost | nums | shape | cal avg/ge5/ge4/roi | val avg/ge5/ge4/roi |", "|---:|---:|---:|---|---:|---:|"]
    for row in rows:
        struct = row["structure"]
        shape = f"{struct['dan_count']}d{struct['tuo_count']}t@{struct['top_n']}"
        lines.append(f"| {row['notes']} | {row['avg_cost']} | {row['numbers']} | {shape} | {short(row['cal'])} | {short(row['val'])} |")
    lines.append("")


def append_pareto(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Validation Pareto Frontier", "", "| notes | cost | nums | shape | val avg/ge5/ge4/roi |", "|---:|---:|---:|---|---:|"]
    for row in rows:
        struct = row["structure"]
        shape = f"{struct['dan_count']}d{struct['tuo_count']}t@{struct['top_n']}"
        lines.append(f"| {row['notes']} | {row['avg_cost']} | {row['numbers']} | {shape} | {short(row['val'])} |")
    lines.append("")


def short(row: Mapping[str, Any]) -> str:
    return f"{row['avg']}/{row['ge5']}/{row['ge4']}/{row['roi']}"


def short_pool(row: Mapping[str, Any]) -> str:
    return f"{row['avg']}/{row['ge5']}/{row['ge4']}"


def join(values: Sequence[int]) -> str:
    return "-".join(str(value) for value in values)
