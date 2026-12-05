#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Walk-forward validation for recent mingpan predictions."""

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


import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Sequence, Set

from mingpan_analysis_core import AnalysisOptions, analyze_target, extract_numbers, sort_records, zone
from mingpan_chart_loader import load_full_chart_records
from mingpan_combos import DANTUO_HIT_THRESHOLDS, PICK5_HIT_THRESHOLDS
from mingpan_data_utils import DEFAULT_CORE_SIZE, DEFAULT_POOL_SIZE, TAIL_COUNT
from mingpan_meihua import attach_meihua_tags
from mingpan_theory import attach_theory_tags


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_GAME = "keno8"
DEFAULT_ISSUES = 30
METRIC_PRECISION = 4


def default_charts_path(game: str) -> Path:
    return PROJECT_ROOT / "data" / "predict" / f"{game}_predict_data.json"


def default_full_charts_path(game: str) -> Path:
    return PROJECT_ROOT / "data" / "full" / f"{game}_charts_full.json"


def default_interim_charts_path(game: str) -> Path:
    return PROJECT_ROOT / "data" / "interim" / f"{game}_charts.json"


def default_output_dir() -> Path:
    return PROJECT_ROOT / "reports" / "mingpan_last30"


def load_records(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"命盘数据必须是列表: {path}")
    return sort_records(payload)


def settled_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(record) for record in records if record.get("numbers")]


def load_full_records(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"完整命盘数据必须是列表: {path}")
    return payload


def target_indexes(records: Sequence[Dict[str, Any]], issues: int) -> List[int]:
    indexes = [index for index, record in enumerate(records) if extract_numbers(record)]
    if len(indexes) < issues:
        raise ValueError(f"可验证期数不足: 需要{issues}, 实际 {len(indexes)}")
    return indexes[-issues:]


def tail_coverage(actual: Sequence[int], tails: Sequence[int]) -> float:
    if not actual:
        raise ValueError("目标期没有开奖号，无法验证")
    tail_set = set(tails)
    return len([number for number in actual if number % TAIL_COUNT in tail_set]) / len(actual)


def zone_hit_all(pool_hits: Sequence[int]) -> bool:
    return {"L", "M", "H"}.issubset({zone(number) for number in pool_hits})


def validate_records(records: Sequence[Dict[str, Any]], options: AnalysisOptions, issues: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for index in target_indexes(records, issues):
        target = records[index]
        result = analyze_target(records[:index], target, options)
        actual = set(extract_numbers(target))
        rows.append(build_row(target=target, result=result, actual=actual))
    return {"game": options.game, "issues": issues, "rows": rows, "metrics": summarize(rows)}


def build_row(*, target: Dict[str, Any], result: Dict[str, Any], actual: Set[int]) -> Dict[str, Any]:
    pool_hits = sorted(actual & set(result["pool15"]))
    play = result["play_suggestions"]
    hits = result["play_hits"]
    top_ranked = [int(row["number"]) for row in result["top_ranked"]]
    return {
        "period": target.get("period"),
        "date": target.get("date"),
        "actual_numbers": sorted(actual),
        "pool_hits": pool_hits,
        "pool_hit_count": len(pool_hits),
        "core_hits": sorted(actual & set(result["core_numbers"])),
        "primary_tail_coverage": tail_coverage(list(actual), result["tail_analysis"]["primary_tails"]),
        "drift_tail_coverage": tail_coverage(list(actual), result["tail_analysis"]["drift_tails"]),
        "zone_all_hit": zone_hit_all(pool_hits),
        "cold_hit": bool(actual & cold_defense_numbers(result)),
        "same_chart_insufficient": result["same_chart_insufficient"],
        "pool15": result["pool15"],
        "core_numbers": result["core_numbers"],
        "top_ranked": top_ranked,
        "ranked_pool": play["ranked_pool"],
        "pick5": play["pick5"]["numbers"],
        "pick5_hits": hits["pick5_hits"],
        "pick5_hit_count": hits["pick5_hit_count"],
        "dantuo": play["dantuo"],
        "dantuo_dan_hits": hits["dantuo_dan_hits"],
        "dantuo_tuo_hits": hits["dantuo_tuo_hits"],
        "dantuo_best_ticket_hit_count": hits["dantuo_best_ticket_hit_count"],
        "dantuo_best_tickets": hits["dantuo_best_tickets"],
    }


def cold_defense_numbers(result: Dict[str, Any]) -> Set[int]:
    return {
        int(number)
        for number, reasons in result["number_reasons"].items()
        if "cold_defense" in reasons[0]
    }


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = summarize_metrics(rows)
    metrics["windows"] = summarize_windows(rows)
    return metrics


def summarize_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    if total <= 0:
        raise ValueError("没有可汇总的验证记录")
    metrics = {
        "avg_pool_hits": avg(rows, "pool_hit_count"),
        "max_pool_hits": max(row["pool_hit_count"] for row in rows),
        "min_pool_hits": min(row["pool_hit_count"] for row in rows),
        "core_hit_rate": rate(rows, "core_hits"),
        "avg_primary_tail_coverage": avg(rows, "primary_tail_coverage"),
        "avg_drift_tail_coverage": avg(rows, "drift_tail_coverage"),
        "three_zone_hit_rate": rate(rows, "zone_all_hit"),
        "cold_rebound_hit_rate": rate(rows, "cold_hit"),
        "same_chart_insufficient_count": sum(1 for row in rows if row["same_chart_insufficient"]),
        "avg_pick5_hits": avg(rows, "pick5_hit_count"),
        "avg_dantuo_dan_hits": avg(rows, "dantuo_dan_hits", count_values=True),
        "avg_dantuo_best_ticket_hits": avg(rows, "dantuo_best_ticket_hit_count"),
    }
    metrics.update(floor_metrics(rows, "pool_hit_count", "pool_hit"))
    metrics.update(floor_metrics(rows, "pick5_hit_count", "pick5_hit"))
    metrics.update(floor_metrics(rows, "dantuo_best_ticket_hit_count", "dantuo_best_hit"))
    metrics.update(threshold_rates(rows=rows, field="pick5_hit_count", thresholds=PICK5_HIT_THRESHOLDS, prefix="pick5_hit"))
    metrics.update(threshold_rates(rows=rows, field="dantuo_best_ticket_hit_count", thresholds=DANTUO_HIT_THRESHOLDS, prefix="dantuo_best_hit"))
    return metrics


def summarize_windows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {
        str(size): summarize_metrics(rows[-size:])
        for size in (12, 40, 100)
        if len(rows) >= size
    }


def avg(rows: Sequence[Dict[str, Any]], field: str, count_values: bool = False) -> float:
    values = [len(row[field]) if count_values else row[field] for row in rows]
    return round(mean(values), METRIC_PRECISION)


def rate(rows: Sequence[Dict[str, Any]], field: str) -> float:
    return round(sum(1 for row in rows if row[field]) / len(rows), METRIC_PRECISION)


def floor_metrics(rows: Sequence[Dict[str, Any]], field: str, prefix: str) -> Dict[str, Any]:
    values = [row[field] for row in rows]
    zero = sum(1 for value in values if value == 0)
    return {
        f"{prefix}_zero_count": zero,
        f"{prefix}_min": min(values),
        f"{prefix}_hit_rate": round((len(values) - zero) / len(values), METRIC_PRECISION),
        f"{prefix}_all_hit": zero == 0,
    }


def threshold_rates(
    *,
    rows: Sequence[Dict[str, Any]],
    field: str,
    thresholds: Sequence[int],
    prefix: str,
) -> Dict[str, float]:
    return {
        f"{prefix}_ge{threshold}_rate": round(
            sum(1 for row in rows if row[field] >= threshold) / len(rows),
            METRIC_PRECISION,
        )
        for threshold in thresholds
    }


def format_validation_markdown(report: Dict[str, Any]) -> str:
    metrics = report["metrics"]
    lines = [
        f"# {report['game']} 最近{report['issues']}期命盘滚动验证",
        "",
        f"- 15码池平均命中: {metrics['avg_pool_hits']}",
        f"- 15码池最高/最低命中: {metrics['max_pool_hits']} / {metrics['min_pool_hits']}",
        f"- 15码池每期命中: all_hit={metrics['pool_hit_all_hit']} / zero={metrics['pool_hit_zero_count']} / min={metrics['pool_hit_min']}",
        f"- 核心胆码命中率: {metrics['core_hit_rate']}",
        f"- 5码平均命中: {metrics['avg_pick5_hits']}",
        f"- 5码每期命中: all_hit={metrics['pick5_hit_all_hit']} / zero={metrics['pick5_hit_zero_count']} / min={metrics['pick5_hit_min']}",
        f"- 5码命中>=2 / >=3: {metrics['pick5_hit_ge2_rate']} / {metrics['pick5_hit_ge3_rate']}",
        f"- 3胆平均命中: {metrics['avg_dantuo_dan_hits']}",
        f"- 3胆5拖最佳展开平均命中: {metrics['avg_dantuo_best_ticket_hits']}",
        f"- 胆拖最佳展开每期命中: all_hit={metrics['dantuo_best_hit_all_hit']} / zero={metrics['dantuo_best_hit_zero_count']} / min={metrics['dantuo_best_hit_min']}",
        f"- 胆拖最佳展开>=3 / >=4 / >=5: {metrics['dantuo_best_hit_ge3_rate']} / {metrics['dantuo_best_hit_ge4_rate']} / {metrics['dantuo_best_hit_ge5_rate']}",
        f"- 主尾覆盖率: {metrics['avg_primary_tail_coverage']}",
        f"- 漂移尾覆盖率: {metrics['avg_drift_tail_coverage']}",
        f"- 三分区均命中率: {metrics['three_zone_hit_rate']}",
        f"- 极冷回补命中率: {metrics['cold_rebound_hit_rate']}",
        f"- 同盘样本不足次数: {metrics['same_chart_insufficient_count']}",
        "",
    ]
    append_window_metrics(lines, metrics["windows"])
    lines.append("## 明细")
    append_rows(lines, report["rows"])
    return "\n".join(lines) + "\n"


def append_window_metrics(lines: List[str], windows: Dict[str, Dict[str, Any]]) -> None:
    lines.extend(["## 12/40/100窗口", "", "| 窗口 | 15码avg | 5码avg | 5码zero/min | 5码>=3 | 胆拖best avg | 胆拖zero/min | 胆拖>=5 |", "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for key in ("12", "40", "100"):
        if key not in windows:
            continue
        row = windows[key]
        lines.append(f"| {key} | {row['avg_pool_hits']} | {row['avg_pick5_hits']} | {row['pick5_hit_zero_count']}/{row['pick5_hit_min']} | {row['pick5_hit_ge3_rate']} | {row['avg_dantuo_best_ticket_hits']} | {row['dantuo_best_hit_zero_count']}/{row['dantuo_best_hit_min']} | {row['dantuo_best_hit_ge5_rate']} |")
    lines.append("")


def append_rows(lines: List[str], rows: Sequence[Dict[str, Any]]) -> None:
    for row in rows:
        lines.append(
            f"- {row['period']}: 15码命中{row['pool_hit_count']} {row['pool_hits']} | "
            f"5码命中{row['pick5_hit_count']} {row['pick5_hits']} | "
            f"胆拖最佳{row['dantuo_best_ticket_hit_count']} {row['dantuo_best_tickets']} | "
            f"5码 {row['pick5']} | 胆 {row['dantuo']['dan']} 拖 {row['dantuo']['tuo']}"
        )


def write_report(report: Dict[str, Any], output_dir: Path, game: str) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_dir / f"{game}_validation.json",
        "md": output_dir / f"{game}_validation.md",
    }
    paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["md"].write_text(format_validation_markdown(report), encoding="utf-8")
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="最近30期命盘 walk-forward 验证")
    parser.add_argument("--game", default=DEFAULT_GAME)
    parser.add_argument("--charts", type=Path, help="默认 dataset/full/<game>_charts_lite.json")
    parser.add_argument("--full-charts", type=Path, help="默认 dataset/full/<game>_charts_full.json")
    parser.add_argument("--issues", type=int, default=DEFAULT_ISSUES)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE)
    parser.add_argument("--core-size", type=int, default=DEFAULT_CORE_SIZE)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    options = AnalysisOptions(game=args.game, pool_size=args.pool_size, core_size=args.core_size)
    charts_path = (args.charts or default_charts_path(args.game)).resolve()
    full_charts_path = (args.full_charts or default_full_charts_path(args.game)).resolve()
    interim_charts_path = default_interim_charts_path(args.game).resolve()
    full_records = load_full_chart_records(full_charts_path, interim_charts_path)
    records = attach_meihua_tags(attach_theory_tags(settled_records(load_records(charts_path)), full_records))
    report = validate_records(records, options, args.issues)
    paths = write_report(report, args.output_dir.resolve(), args.game)
    print(f"[OK] 验证完成: {paths['json']}")
    print(f"[OK] 报告完成: {paths['md']}")
    print(f"[METRIC] 15码池平均命中: {report['metrics']['avg_pool_hits']}")
    print(f"[METRIC] 5码平均命中: {report['metrics']['avg_pick5_hits']}")
    print(f"[METRIC] 胆拖最佳展开平均命中: {report['metrics']['avg_dantuo_best_ticket_hits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
