#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sweep short-history windows for same-chart mingpan evidence."""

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
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

import experiment_playtype_profit as profit
from mingpan_data_utils import NUMBER_MAX, NUMBER_MIN, extract_numbers, number_counter, records_with_numbers, same_chart_records, sort_records


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_PATH = PROJECT_ROOT / "data" / "predict" / "keno8_predict_data.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
REPORT_JSON = OUTPUT_DIR / "keno8_mingpan_same_chart_window_sweep.json"
REPORT_MD = OUTPUT_DIR / "keno8_mingpan_same_chart_window_sweep.md"
ISSUES = 180
MIN_SAMPLES = 3
PICK_SIZE = 5
POOL_SIZE = 15
BASE_WINDOW = 200
CURRENT_REPORT_LIMIT = 12
TOP_REPORT_LIMIT = 12
DRAW_WINDOWS = (60, 120, 180, 240, 360, 720, 1080, 0)
SAMPLE_WINDOWS = (3, 5, 8, 12, 20, 0)


@dataclass(frozen=True)
class Config:
    scope: str
    window: int
    mode: str
    size: int


def configs() -> list[Config]:
    rows: list[Config] = []
    for size in (PICK_SIZE, POOL_SIZE):
        for mode in ("count", "lift"):
            rows.extend(Config("draw", window, mode, size) for window in DRAW_WINDOWS)
            rows.extend(Config("sample", window, mode, size) for window in SAMPLE_WINDOWS)
    return rows


def load_records() -> list[dict[str, Any]]:
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise ValueError(f"prediction data must be a list: {DATA_PATH}")
    return sort_records(payload)


def settled_indexes(records: Sequence[Mapping[str, Any]]) -> list[int]:
    return [index for index, record in enumerate(records) if record.get("numbers")]


def evaluate(records: Sequence[dict[str, Any]], cfg: Config) -> dict[str, Any]:
    rows = [evaluate_period(records, index, cfg) for index in settled_indexes(records)[-ISSUES:]]
    tested = [row for row in rows if row["status"] == "tested"]
    return {"config": asdict(cfg), "name": config_name(cfg), "rows": rows, "skipped": len(rows) - len(tested), "metrics": metrics(tested)}


def evaluate_period(records: Sequence[dict[str, Any]], index: int, cfg: Config) -> dict[str, Any]:
    history, target = records[:index], records[index]
    ranked, sample = ranked_numbers(history, target, cfg)
    if sample < MIN_SAMPLES:
        return {"period": target["period"], "status": "skipped", "sample": sample}
    ticket = ranked[:cfg.size]
    actual = set(extract_numbers(target))
    hits = sorted(actual & set(ticket))
    return {"period": target["period"], "status": "tested", "sample": sample, "size": cfg.size, "ticket": ticket, "hit_count": len(hits), "hits": hits}


def ranked_numbers(history: Sequence[dict[str, Any]], target: Mapping[str, Any], cfg: Config) -> tuple[list[int], int]:
    known = scoped_known(records_with_numbers(history), cfg)
    chart = same_chart_records(known, dict(target))
    chart = scoped_chart(chart, cfg)
    scores = score_map(chart, known[-BASE_WINDOW:], cfg.mode)
    ranked = sorted(range(NUMBER_MIN, NUMBER_MAX + 1), key=lambda number: (-scores[number], number))
    return ranked, len(chart)


def scoped_known(history: Sequence[dict[str, Any]], cfg: Config) -> list[dict[str, Any]]:
    if cfg.scope == "draw" and cfg.window > 0:
        return list(history[-cfg.window:])
    return list(history)


def scoped_chart(chart: Sequence[dict[str, Any]], cfg: Config) -> list[dict[str, Any]]:
    if cfg.scope == "sample" and cfg.window > 0:
        return list(chart[-cfg.window:])
    return list(chart)


def score_map(chart: Sequence[dict[str, Any]], base: Sequence[dict[str, Any]], mode: str) -> dict[int, float]:
    if mode == "count":
        counts = number_counter(chart)
        return {number: float(counts[number]) for number in range(NUMBER_MIN, NUMBER_MAX + 1)}
    if mode == "lift":
        return lift_scores(number_counter(chart), len(chart), number_counter(base), len(base))
    raise ValueError(f"unknown mode: {mode}")


def lift_scores(counts: Counter[int], samples: int, base_counts: Counter[int], base_samples: int) -> dict[int, float]:
    if samples <= 0 or base_samples <= 0:
        return {number: 0.0 for number in range(NUMBER_MIN, NUMBER_MAX + 1)}
    return {number: (counts[number] / samples) / max(base_counts[number] / base_samples, 0.001) for number in range(NUMBER_MIN, NUMBER_MAX + 1)}


def metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    hits = [int(row["hit_count"]) for row in rows]
    return {
        "n": len(rows), "avg": round(mean(hits), 4), "avg_sample": round(mean(int(row["sample"]) for row in rows), 4),
        "ge3": sum(hit >= 3 for hit in hits), "ge4": sum(hit >= 4 for hit in hits),
        "ge5": sum(hit >= 5 for hit in hits), "roi": roi(hits, int(rows[0]["size"])),
        "exact": dict(sorted(Counter(hits).items())),
    }


def roi(hits: Sequence[int], size: int) -> float | None:
    if size != PICK_SIZE:
        return None
    payout = sum(profit.PAYOUTS[PICK_SIZE].get(hit, 0.0) for hit in hits)
    return round(payout / (profit.NOTE_COST * len(hits)), 4)


def config_name(cfg: Config) -> str:
    window = "all" if cfg.window == 0 else str(cfg.window)
    return f"{cfg.scope}_{window}_{cfg.mode}_top{cfg.size}"


def current_rows(records: Sequence[dict[str, Any]], reports: Sequence[Mapping[str, Any]], size: int) -> list[dict[str, Any]]:
    target = records[-1]
    rows = []
    selected = [report for report in reports if int(report["config"]["size"]) == size]
    for report in top_reports(selected, CURRENT_REPORT_LIMIT):
        cfg = Config(**report["config"])
        ranked, sample = ranked_numbers(records[:-1], target, cfg)
        rows.append({"name": report["name"], "sample": sample, "numbers": ranked[:cfg.size]})
    return rows


def top_reports(reports: Sequence[Mapping[str, Any]], size: int) -> list[Mapping[str, Any]]:
    return sorted(reports, key=report_key, reverse=True)[:size]


def report_key(report: Mapping[str, Any]) -> tuple[float, ...]:
    metric = report["metrics"]
    return metric.get("avg", 0.0), metric.get("ge4", 0), metric.get("ge3", 0), metric.get("roi") or 0.0


def build_report() -> dict[str, Any]:
    records = load_records()
    reports = [evaluate(records, cfg) for cfg in configs()]
    return {
        "scope": [len(records), records[0]["period"], records[-1]["period"]],
        "issues": ISSUES,
        "min_samples": MIN_SAMPLES,
        "current_top_pick5": current_rows(records, reports, PICK_SIZE),
        "current_top_pool15": current_rows(records, reports, POOL_SIZE),
        "top_pick5": [compact(report) for report in top_by_size(reports, PICK_SIZE)],
        "top_pool15": [compact(report) for report in top_by_size(reports, POOL_SIZE)],
        "all_reports": reports,
    }


def top_by_size(reports: Sequence[Mapping[str, Any]], size: int) -> list[Mapping[str, Any]]:
    rows = [report for report in reports if int(report["config"]["size"]) == size and report["metrics"].get("n", 0) > 0]
    return top_reports(rows, TOP_REPORT_LIMIT)


def compact(report: Mapping[str, Any]) -> dict[str, Any]:
    return {"name": report["name"], "config": report["config"], "skipped": report["skipped"], "metrics": report["metrics"]}


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Mingpan Same-Chart Window Sweep", "", f"- scope: {report['scope']}", f"- issues: {report['issues']}", f"- min_samples: {report['min_samples']}", ""]
    append_current(lines, "Current Pick5 From Best Windows", report["current_top_pick5"])
    append_current(lines, "Current Pool15 From Best Windows", report["current_top_pool15"])
    append_table(lines, "Top Pick5 Windows", report["top_pick5"])
    append_table(lines, "Top 15-Number Pool Windows", report["top_pool15"])
    return "\n".join(lines) + "\n"


def append_current(lines: list[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| config | sample | numbers |", "|---|---:|---|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['sample']} | {'-'.join(map(str, row['numbers']))} |")
    lines.append("")


def append_table(lines: list[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| config | tested/skipped | avg | avg_sample | ge5 | ge4 | ge3 | roi | exact |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for report in rows:
        metric = report["metrics"]
        lines.append(f"| {report['name']} | {metric['n']}/{report['skipped']} | {metric['avg']} | {metric['avg_sample']} | {metric['ge5']} | {metric['ge4']} | {metric['ge3']} | {metric['roi']} | {metric['exact']} |")
    lines.append("")


def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
