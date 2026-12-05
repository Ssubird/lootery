#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Search low-dan dantuo hedges for the mingpan candidate pools."""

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
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import experiment_mingpan_line_fusion as ming
from mingpan_dantuo_elbow_core import (
    PICK_SIZE,
    SPLIT,
    TOP_NS,
    Structure,
    current_pack,
    dantuo_row,
    flags_for,
    position_candidates,
    preselect_candidates,
    ranked_rows,
    structures_for_shape,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
REPORT_JSON = OUTPUT_DIR / "keno8_mingpan_dan_risk_hedge.json"
REPORT_MD = OUTPUT_DIR / "keno8_mingpan_dan_risk_hedge.md"
MAX_NOTES = 56
MAX_DAN = 2


def build_report() -> dict[str, Any]:
    points = ming.load_points()
    rows = search_rows(points)
    selected = select_rows(rows)
    return {
        "scope": [len(points), points[0]["period"], points[-1]["period"]],
        "split": {"calibration": SPLIT, "validation": len(points) - SPLIT},
        "rows_by_notes": rows,
        "selected": selected,
        "current": {name: current_pack(row) for name, row in selected.items()},
    }


def search_rows(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    candidates = preselect_candidates(points)
    actuals = [point["actual"] for point in points]
    best: dict[int, dict[str, Any]] = {}
    for candidate in candidates:
        ranks = ranked_rows(points, candidate.config)
        for top_n in TOP_NS:
            flags = flags_for(ranks, actuals, top_n)
            for struct in low_dan_structures(top_n, flags[:SPLIT]):
                row = dantuo_row(candidate, struct, flags)
                update_best(best, row)
    return sorted(best.values(), key=lambda row: row["notes"])


def low_dan_structures(top_n: int, cal_flags: Sequence[Sequence[bool]]) -> list[Structure]:
    positions = position_candidates(cal_flags)
    rows: list[Structure] = []
    for dan_count in range(MAX_DAN + 1):
        choose = PICK_SIZE - dan_count
        for tuo_count in range(choose, 9):
            if dan_count + tuo_count > top_n or math.comb(tuo_count, choose) > MAX_NOTES:
                continue
            rows.extend(structures_for_shape(top_n, dan_count, tuo_count, positions))
    return rows


def update_best(best: dict[int, dict[str, Any]], row: Mapping[str, Any]) -> None:
    notes = int(row["notes"])
    if notes not in best or risk_key(row) > risk_key(best[notes]):
        best[notes] = dict(row)


def risk_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    dan_count = float(row["structure"]["dan_count"])
    metric = row["cal"]
    score = metric["ge5"] - dan_count * 1.4 + metric["avg"] * 0.35 + metric["ge4"] / metric["n"] * 0.3
    return score, metric["ge5"], metric["avg"], metric["roi"]


def select_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "low_cost_hedge": min((row for row in rows if row["notes"] >= 10), key=lambda row: (row["notes"], -row["cal"]["avg"])),
        "first_ge5_validation": min((row for row in rows if row["val"]["ge5"] > 0), key=lambda row: (row["notes"], -row["val"]["ge5"])),
        "best_ge5_validation": max(rows, key=lambda row: (row["val"]["ge5"], row["val"]["avg"], -row["notes"])),
        "risk_score": max(rows, key=risk_key),
    }


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Mingpan Dan Risk Hedge", "", f"- scope: {report['scope']}", f"- split: {report['split']}", ""]
    append_selected(lines, report)
    append_rows(lines, report["rows_by_notes"])
    return "\n".join(lines) + "\n"


def append_selected(lines: list[str], report: Mapping[str, Any]) -> None:
    lines += ["## Selected Hedges", "", "| profile | notes | cost | dan | tuo | cal avg/ge5/ge4/roi | val avg/ge5/ge4/roi |", "|---|---:|---:|---|---|---:|---:|"]
    for name, row in report["selected"].items():
        current = report["current"][name]
        lines.append(f"| {name} | {current['notes']} | {current['cost']} | {join(current['dan'])} | {join(current['tuo'])} | {short(row['cal'])} | {short(row['val'])} |")
    lines.append("")


def append_rows(lines: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    lines += ["## Low-Dan Rows By Cost", "", "| notes | cost | shape | cal avg/ge5/ge4/roi | val avg/ge5/ge4/roi |", "|---:|---:|---|---:|---:|"]
    for row in rows:
        struct = row["structure"]
        shape = f"{struct['dan_count']}d{struct['tuo_count']}t@{struct['top_n']}"
        lines.append(f"| {row['notes']} | {row['avg_cost']} | {shape} | {short(row['cal'])} | {short(row['val'])} |")
    lines.append("")


def short(row: Mapping[str, Any]) -> str:
    return f"{row['avg']}/{row['ge5']}/{row['ge4']}/{row['roi']}"


def join(values: Sequence[int]) -> str:
    return "-".join(str(value) for value in values)


def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
