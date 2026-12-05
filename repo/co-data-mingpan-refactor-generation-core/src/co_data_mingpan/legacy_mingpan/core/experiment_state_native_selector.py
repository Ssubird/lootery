#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Report builder for the state-native Keno8 selector."""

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


import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

import experiment_playtype_profit as profit
from attention_bayes_kernel_core import Config, ranked_from_sources, ranked_numbers
from attention_bayes_kernel_report import current_sources
from state_native_selector_core import (
    COLD_WINDOW,
    NativeConfig,
    PICK_SIZE,
    Snapshot,
    build_snapshots,
    config_grid,
    rank_ticket,
    row_numbers,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
REPORT_JSON = OUTPUT_DIR / "keno8_state_native_selector.json"
REPORT_MD = OUTPUT_DIR / "keno8_state_native_selector.md"
DANTUO_DAN_SIZE = 2
DANTUO_POOL_SIZE = 7
DANTUO_TUO_SIZE = 3
DANTUO_NOTE_COUNT = 10


@dataclass(frozen=True)
class EvalPoint:
    raw_pos: int
    actual: frozenset[int]
    att_rank: tuple[int, ...]


@dataclass(frozen=True)
class SearchContext:
    rows: Sequence[Mapping[str, Any]]
    snapshots: Sequence[Snapshot]
    positions: Mapping[str, int]
    state: Any


@dataclass(frozen=True)
class EvalContext:
    points: Sequence[EvalPoint]
    snapshots: Sequence[Snapshot]
    att_name: str


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def raw_rows() -> list[dict[str, Any]]:
    rows = read_json(PROJECT_ROOT / "data/raw/keno8_history.json")
    return sorted(rows, key=lambda row: int(row["period"]))


def raw_index(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {str(row["period"]): index for index, row in enumerate(rows)}


def attention_config_rows() -> list[dict[str, Any]]:
    report = read_json(OUTPUT_DIR / "keno8_attention_bayes_kernel.json")
    rows = report["top_pick5"][:2] + report["top_dantuo20"][:2]
    return list({row["config"]["name"]: row["config"] for row in rows}.values())


def eval_points(ctx: SearchContext, cfg: Config) -> list[EvalPoint]:
    points: list[EvalPoint] = []
    for index in range(max(cfg.window, COLD_WINDOW), len(ctx.state.periods)):
        period = ctx.state.periods[index]
        raw_pos = ctx.positions[period]
        points.append(EvalPoint(raw_pos, row_numbers(ctx.rows[raw_pos]), tuple(ranked_numbers(ctx.state, index, cfg))))
    return points


def evaluate(ctx: EvalContext, cfg: NativeConfig) -> dict[str, Any]:
    pick_hits: list[int] = []
    pack_hits: list[int] = []
    pack_payouts: list[float] = []
    for point in ctx.points:
        ranked = rank_ticket(ctx.snapshots[point.raw_pos], point.att_rank, cfg)
        pick_hits.append(len(set(ranked[:PICK_SIZE]) & point.actual))
        best, payout = dantuo_result(ranked, point.actual)
        pack_hits.append(best)
        pack_payouts.append(payout)
    return {"att_config": ctx.att_name, "config": asdict(cfg), "pick5": play_metric(pick_hits), "dantuo20": pack_metric(pack_hits, pack_payouts)}


def dantuo_result(ranked: Sequence[int], actual: frozenset[int]) -> tuple[int, float]:
    dan = list(ranked[:DANTUO_DAN_SIZE])
    tuo = list(ranked[DANTUO_DAN_SIZE:DANTUO_POOL_SIZE])
    hits = [len(set(dan + list(combo)) & actual) for combo in itertools.combinations(tuo, DANTUO_TUO_SIZE)]
    payout = sum(profit.PAYOUTS[PICK_SIZE].get(hit, 0.0) for hit in hits)
    return max(hits), payout


def play_metric(hits: Sequence[int]) -> dict[str, Any]:
    payouts = [profit.PAYOUTS[PICK_SIZE].get(hit, 0.0) for hit in hits]
    return metric(hits, payouts, profit.NOTE_COST * len(hits))


def pack_metric(hits: Sequence[int], payouts: Sequence[float]) -> dict[str, Any]:
    return metric(hits, payouts, profit.NOTE_COST * DANTUO_NOTE_COUNT * len(hits))


def metric(hits: Sequence[int], payouts: Sequence[float], cost: float) -> dict[str, Any]:
    payout = sum(payouts)
    return {"n": len(hits), "avg": round(mean(hits), 4), "ge3": sum(h >= 3 for h in hits), "ge4": sum(h >= 4 for h in hits), "ge5": sum(h >= 5 for h in hits), "net": round(payout - cost, 2), "roi": round(payout / cost, 4)}


def build_report() -> dict[str, Any]:
    rows = raw_rows()
    ctx = SearchContext(rows, build_snapshots(rows), raw_index(rows), make_attention_state())
    results = search_results(ctx)
    pick = best_row(results, "pick5", ("avg", "ge4", "roi"))
    dantuo = best_row(results, "dantuo20", ("ge5", "roi", "avg"))
    return report_payload(ctx, pick, dantuo)


def search_results(ctx: SearchContext) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for att_obj in attention_config_rows():
        cfg = Config(**att_obj)
        eval_ctx = EvalContext(eval_points(ctx, cfg), ctx.snapshots, cfg.name)
        for native_cfg in config_grid():
            row = evaluate(eval_ctx, native_cfg)
            row["att_config_obj"] = dict(att_obj)
            results.append(row)
    return results


def best_row(rows: Sequence[Mapping[str, Any]], key: str, fields: Sequence[str]) -> dict[str, Any]:
    return dict(sorted(rows, key=lambda row: tuple(-row[key][field] for field in fields))[0])


def report_payload(ctx: SearchContext, pick: Mapping[str, Any], dantuo: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "scope": [len(ctx.state.periods), ctx.state.periods[0], ctx.state.periods[-1]],
        "model": model_notes(),
        "current_state": dict(ctx.snapshots[-1].state),
        "current_cold20": list(ctx.snapshots[-1].cold20),
        "best_pick5": compact(pick, "pick5"),
        "best_dantuo20": compact(dantuo, "dantuo20"),
        "current": {"pick5": current_block(ctx, pick), "dantuo20": current_block(ctx, dantuo)},
    }


def compact(row: Mapping[str, Any], key: str) -> dict[str, Any]:
    return {"att_config": row["att_config"], "att_config_obj": row["att_config_obj"], "config": row["config"], **row[key]}


def current_block(ctx: SearchContext, row: Mapping[str, Any]) -> dict[str, list[int]]:
    att_cfg = Config(**row["att_config_obj"])
    native_cfg = NativeConfig(**row["config"])
    sources = current_sources(att_cfg.depth)
    att = ranked_from_sources(ctx.state, len(ctx.state.periods), att_cfg, sources)
    ranked = rank_ticket(ctx.snapshots[-1], att, native_cfg)
    return {"pick5": ranked[:PICK_SIZE], "dan": ranked[:DANTUO_DAN_SIZE], "tuo": ranked[DANTUO_DAN_SIZE:DANTUO_POOL_SIZE]}


def make_attention_state() -> Any:
    from attention_bayes_kernel_core import make_state
    return make_state()


def model_notes() -> dict[str, str]:
    return {
        "architecture": "状态直接生成号码级权重，输出号码组合，不再先选择候选票类别。",
        "features": "Cold50/遗漏/邻号/重号/尾数/分区/Attention-Bayes/冷锚全部进入同一个号码评分器。",
        "parameters": "cold_threshold 触发冷态；cold_boost 加强冷号；att_weight 加强数据线；anchor_weight 加强数据线命中区域的冷锚邻域。",
        "leakage": "第 t 期回测只使用 t 期之前的开奖、来源预测和状态快照。",
    }


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 State Native Selector", "", f"- scope: {report['scope']}", ""]
    lines.extend(f"- {key}: {value}" for key, value in report["model"].items())
    lines += ["", "## Current State", "", f"- state: {report['current_state']}", f"- cold20: {report['current_cold20']}"]
    lines += ["", f"## Current\n\n- {report['current']}", ""]
    append_row(lines, "Best Pick5", report["best_pick5"])
    append_row(lines, "Best Dantuo20", report["best_dantuo20"])
    return "\n".join(lines) + "\n"


def append_row(lines: list[str], title: str, row: Mapping[str, Any]) -> None:
    keys = ["n", "avg", "ge5", "ge4", "ge3", "net", "roi"]
    lines += [f"## {title}", "", f"- att_config: {row['att_config']}", f"- config: {row['config']}", "", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines.append("| " + " | ".join(str(row[key]) for key in keys) + " |")


def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
