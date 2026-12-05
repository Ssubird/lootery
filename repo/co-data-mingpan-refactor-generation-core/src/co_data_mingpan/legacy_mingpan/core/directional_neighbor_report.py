#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Report formatting for directional neighbor fusion."""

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


import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


def write_outputs(report: Mapping[str, Any], json_path: Path, md_path: Path) -> None:
    cleaned = clean_report(report)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(format_markdown(cleaned), encoding="utf-8")


def clean_report(report: Mapping[str, Any]) -> Dict[str, Any]:
    cleaned = dict(report)
    for key in ("top_profit", "top_avg"):
        cleaned[key] = [clean_row(row) for row in cleaned[key]]
    return cleaned


def clean_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in row.items() if key != "config_obj"}


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Keno8 Directional Neighbor Fusion",
        "",
        f"- scope: {report['scope']}",
        f"- windows: {report['windows']}",
        f"- random_baseline: {report['random_baseline']}",
        "",
    ]
    append_evidence(lines, "Directional Evidence Depth5", report["directional_evidence_depth5"][:14])
    append_evidence(lines, "Directional Evidence Depth12", report["directional_evidence_depth12"][:14])
    append_rows(lines, "Baseline Pick5", report["baseline_pick5"])
    append_rows(lines, "Top Directional Profit", report["top_profit"])
    append_rows(lines, "Top Directional Avg", report["top_avg"])
    lines += ["## Current", "", json.dumps(report["current"], ensure_ascii=False, indent=2), ""]
    return "\n".join(lines) + "\n"


def append_evidence(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| source | exact | up1 | down1 | near1 | near2 | miss_up1 | miss_down1 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['source']} | {row['exact']} | {row['up1']} | {row['down1']} | {row['near1']} | {row['near2']} | {row['miss_up1']} | {row['miss_down1']} |")
    lines.append("")


def append_rows(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| name | n | avg | full | ge5 | payout | cost | net | roi |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['n']} | {row['avg_hits']} | {row['full']} | {row['ge5']} | {row['payout']} | {row['cost']} | {row['net']} | {row['roi']} |")
    lines.append("")
