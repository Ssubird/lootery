#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Profit view for mystic shape-aware Keno8 pick5 strategies."""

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import experiment_mystic_bayes_shapes as shapes
import experiment_playtype_profit as profit
import experiment_route_fusion_optimizer as base
import meta_fusion_runner as fusion
from meta_fusion_data import PICK_SOURCES, aligned_periods, build_actuals, build_tail_contexts, hit_count, load_reports
from mystic_bayes_context import build_contexts


OUTPUT_DIR = base.OUTPUT_DIR
REPORT_JSON = OUTPUT_DIR / "keno8_mystic_shape_profit.json"
REPORT_MD = OUTPUT_DIR / "keno8_mystic_shape_profit.md"
ROUTER_WINDOWS = (24, 40, 80, 120)
OBJECTIVES = ("net", "full", "avg")


@dataclass(frozen=True)
class ShapeEvalContext:
    data: Mapping[str, Any]
    actuals: Mapping[str, Any]
    periods: Sequence[str]
    contexts: Mapping[str, Any]


@dataclass(frozen=True)
class RouteContext:
    values: Mapping[str, List[int]]
    names: Sequence[str]
    window: int
    objective: str


def load_shape_values() -> tuple[List[str], Dict[str, List[int]]]:
    data = load_reports(base.STAGE2_ROOT)
    actuals = build_actuals()
    periods = aligned_periods(data, PICK_SOURCES)
    contexts = build_contexts(periods)
    fusion.TAIL_CONTEXTS = build_tail_contexts(periods)
    ctx = ShapeEvalContext(data, actuals, periods, contexts)
    values = {config.name: evaluate_config(ctx, config) for config in shapes.build_configs()}
    return periods, values


def evaluate_config(ctx: ShapeEvalContext, config: shapes.MysticConfig) -> List[int]:
    hits: List[int] = []
    for index in range(1, len(ctx.periods)):
        ticket = shapes.predict(ctx.data, ctx.actuals, ctx.periods, ctx.contexts, index, config)
        hits.append(hit_count(ticket, ctx.actuals[ctx.periods[index]]))
    return hits


def fixed_rows(values: Mapping[str, List[int]]) -> List[Dict[str, Any]]:
    rows = [profit.payout_row(5, name, hits) for name, hits in values.items()]
    return sorted(rows, key=lambda row: (-row["net"], -row["full"], -row["avg_hits"], row["name"]))


def avg_rows(values: Mapping[str, List[int]]) -> List[Dict[str, Any]]:
    rows = [profit.payout_row(5, name, hits) for name, hits in values.items()]
    return sorted(rows, key=lambda row: (-row["avg_hits"], -row["full"], -row["net"], row["name"]))


def router_rows(values: Mapping[str, List[int]]) -> List[Dict[str, Any]]:
    return sorted(
        [route(values, window, objective) for window in ROUTER_WINDOWS for objective in OBJECTIVES],
        key=lambda row: (-row["net"], -row["full"], -row["avg_hits"], row["name"]),
    )


def route(values: Mapping[str, List[int]], window: int, objective: str) -> Dict[str, Any]:
    names = list(values)
    ctx = RouteContext(values, names, window, objective)
    routed: List[int] = []
    choices: Dict[str, int] = {}
    total = len(next(iter(values.values())))
    for index in range(window, total):
        name = choose_name(ctx, index)
        choices[name] = choices.get(name, 0) + 1
        routed.append(values[name][index])
    row = profit.payout_row(5, f"shape_w{window}_{objective}", routed)
    row["choices"] = top_choices(choices)
    return row


def choose_name(ctx: RouteContext, index: int) -> str:
    return max(ctx.names, key=lambda name: route_score(ctx.values[name][index - ctx.window:index], ctx.objective))


def route_score(hits: Sequence[int], objective: str) -> tuple[float, float, float]:
    row = profit.payout_row(5, "train", list(hits))
    if objective == "full":
        return row["full"], row["net"], row["avg_hits"]
    if objective == "avg":
        return row["avg_hits"], row["net"], row["full"]
    return row["net"], row["full"], row["avg_hits"]


def top_choices(choices: Mapping[str, int]) -> Dict[str, int]:
    return dict(sorted(choices.items(), key=lambda item: (-item[1], item[0]))[:8])


def current_shape_tickets() -> Dict[str, Any]:
    current = read_json(OUTPUT_DIR / "keno8_current_fusion_recommendation.json")
    directional = read_json(OUTPUT_DIR / "keno8_directional_neighbor_fusion.json")
    ranked = [int(row["number"]) for row in current["ranked_top20"]]
    scores = {int(row["number"]): float(row["score"]) for row in current["ranked_top20"]}
    seed = unique(ranked + directional["current"]["ticket"])
    return {"period": current["period"], **run4_ticket(seed, scores), "cluster_avg_ticket": ranked[:5]}


def run4_ticket(seed: Sequence[int], scores: Mapping[int, float]) -> Dict[str, Any]:
    pool = set(seed)
    runs = [list(range(start, start + 4)) for start in range(1, 78) if all(start + offset in pool for offset in range(4))]
    if not runs:
        return {"run4_profit_ticket": [], "run4_status": "unavailable:no_4_run_shape"}
    run = max(runs, key=lambda item: sum(scores.get(number, 0.0) for number in item))
    return {"run4_profit_ticket": run + best_fill(seed, run), "run4_status": "available"}


def best_fill(seed: Sequence[int], selected: Sequence[int]) -> List[int]:
    for number in seed:
        if number not in selected:
            return [number]
    raise ValueError("cannot fill run4 ticket")


def unique(values: Sequence[int]) -> List[int]:
    result: List[int] = []
    for value in values:
        if int(value) not in result:
            result.append(int(value))
    return result


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def book_hypotheses() -> List[Dict[str, str]]:
    return [
        {"book": "pattern.md 火贪/铃贪", "shape": "burst/run4", "rule": "爆发、横发意象映射到连号冲击票"},
        {"book": "pattern.md 杀破狼", "shape": "neighbor/run4", "rule": "动荡和不守成映射到邻号与连续段"},
        {"book": "pattern.md 禄马交驰", "shape": "neighbor/span", "rule": "天马流动性映射到号码位移和跨度"},
        {"book": "minor-star.md 禄存", "shape": "cluster/tail", "rule": "稳定和本钱意象映射到同尾聚集"},
    ]


def build_report() -> Dict[str, Any]:
    periods, values = load_shape_values()
    return {
        "scope": [len(periods), periods[0], periods[-1]],
        "definitions": {"run4": "开奖号码含4个连续号", "same_tail5": "开奖号码同尾至少5个"},
        "book_hypotheses": book_hypotheses(),
        "fixed_profit": fixed_rows(values)[:12],
        "fixed_avg": avg_rows(values)[:12],
        "routers": router_rows(values),
        "current": current_shape_tickets(),
    }


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Mystic Shape Profit", "", f"- scope: {report['scope']}", f"- definitions: {report['definitions']}", ""]
    append_books(lines, report["book_hypotheses"])
    append_rows(lines, "Fixed Shape Profit", report["fixed_profit"])
    append_rows(lines, "Fixed Shape Avg", report["fixed_avg"])
    append_rows(lines, "Shape Routers", report["routers"])
    lines += ["## Current Shape Tickets", "", json.dumps(report["current"], ensure_ascii=False, indent=2), ""]
    return "\n".join(lines) + "\n"


def append_books(lines: List[str], rows: Sequence[Mapping[str, str]]) -> None:
    lines += ["## Book Hypotheses", "", "| book | shape | rule |", "|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['book']} | {row['shape']} | {row['rule']} |")
    lines.append("")


def append_rows(lines: List[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| name | n | avg | full | ge4 | ge5 | payout | cost | net | roi |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['n']} | {row['avg_hits']} | {row['full']} | {row['exact'].get('4', row['exact'].get(4, 0))} | {row['ge5']} | {row['payout']} | {row['cost']} | {row['net']} | {row['roi']} |")
    lines.append("")


def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
