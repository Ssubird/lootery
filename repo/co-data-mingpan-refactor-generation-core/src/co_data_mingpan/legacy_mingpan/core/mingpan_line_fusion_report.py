#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Markdown formatting for the mingpan line fusion report."""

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
    lines = ["# Keno8 Mingpan Line Fusion", "", f"- scope: {report['scope']}", f"- split: {report['split']}", ""]
    append_current(lines, report["current"])
    append_selected(lines, report["selected"])
    append_slot_templates(lines, report["slot_templates"])
    append_sources(lines, report["source_metrics"])
    append_upper(lines, report["upper_bound"])
    append_digest(lines, report["report_digest"])
    return "\n".join(lines) + "\n"


def append_current(lines: list[str], current: Mapping[str, Any]) -> None:
    lines += ["## Current Fused Mingpan Tickets", "", f"- target_period: {current['period']}", "", "| profile | pick5 | dantuo20 / slots |", "|---|---|---|"]
    for name in ("pick5_avg_selected", "pick5_ge5_selected", "dantuo_ge5_selected"):
        row = current[name]
        lines.append(f"| {name} | {join(row['pick5'])} | dan {join(row['dantuo20']['dan'])} / tuo {join(row['dantuo20']['tuo'])} |")
    slot_row = current["slot_no_drop_template"]
    lines.append(f"| slot_no_drop_template | {join(slot_row['pick5'])} | slots {slot_row['slots']} |")
    lines.append("")


def append_selected(lines: list[str], selected: Mapping[str, Any]) -> None:
    lines += ["## Strict 120->60 Selection", "", "| profile | cal pick avg/ge5/roi | val pick avg/ge5/roi | cal dt avg/ge5/roi | val dt avg/ge5/roi |", "|---|---:|---:|---:|---:|"]
    for name, row in selected.items():
        lines.append(f"| {name} | {short(row['cal_pick5'])} | {short(row['val_pick5'])} | {short(row['cal_dantuo'])} | {short(row['val_dantuo'])} |")
    lines.append("")


def append_slot_templates(lines: list[str], row: Mapping[str, Any]) -> None:
    lines += ["## Robust Slot Template Search", "", f"- candidate_count: {row['candidate_count']}", f"- searched_templates: {row['searched_templates']}", f"- no_drop_templates: {row['no_drop_templates']}", "- slot rule: 每个 slot 取对应来源的第 N 位；重复时用命盘主池顺序补满 5 个号码。", "", "| profile | slots | cal avg/ge5/ge4/roi | val avg/ge5/ge4/roi |", "|---|---|---:|---:|"]
    for name in ("baseline_ming_pick", "no_drop_template", "robust_template", "cal_avg_template", "validation_upper_template"):
        item = row[name]
        lines.append(f"| {name} | {item.get('slots', 'ming_pick')} | {short4(item['cal'])} | {short4(item['val'])} |")
    lines.append("")


def append_sources(lines: list[str], sections: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    lines += ["## Source Pick5 Metrics", ""]
    for section, rows in sections.items():
        lines += [f"### {section}", "", "| source | avg | ge5 | ge4 | ge3 | roi | exact |", "|---|---:|---:|---:|---:|---:|---|"]
        for row in rows:
            metric = row["pick5"]
            lines.append(f"| {row['name']} | {metric['avg']} | {metric['ge5']} | {metric['ge4']} | {metric['ge3']} | {metric['roi']} | {metric['exact']} |")
        lines.append("")


def append_upper(lines: list[str], row: Mapping[str, Any]) -> None:
    lines += ["## Complement Upper Bound", "", f"- avg_union_size: {row['avg_union_size']}", f"- union_coverage: {row['union_coverage']}", f"- perfect_pick5_from_union_upper: {row['pick5_upper']}", f"- unique_hit_sources: {row['unique_hit_sources']}", ""]


def append_digest(lines: list[str], digest: Mapping[str, Any]) -> None:
    lines += ["## Mingpan Report Digest", "", f"- precision_tickets: {digest['precision_tickets']}", f"- directional_ticket: {digest['directional_ticket']}", f"- mystic_shape_tickets: {digest['mystic_shape_tickets']}", ""]


def join(values: Sequence[int]) -> str:
    return "-".join(map(str, values))


def short(row: Mapping[str, Any]) -> str:
    return f"{row['avg']}/{row['ge5']}/{row['roi']}"


def short4(row: Mapping[str, Any]) -> str:
    return f"{row['avg']}/{row['ge5']}/{row['ge4']}/{row['roi']}"
