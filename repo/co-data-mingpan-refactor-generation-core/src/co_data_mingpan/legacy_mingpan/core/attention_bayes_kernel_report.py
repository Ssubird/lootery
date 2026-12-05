#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Report builder for the attention-Bayes kernel experiment."""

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
from pathlib import Path
from typing import Any, Mapping, Sequence

import experiment_route_fusion_optimizer as base
from attention_bayes_kernel_core import Config, build_configs, evaluate_config, make_state, ranked_from_sources


OUTPUT_DIR = base.OUTPUT_DIR
REPORT_JSON = OUTPUT_DIR / "keno8_attention_bayes_kernel.json"
REPORT_MD = OUTPUT_DIR / "keno8_attention_bayes_kernel.md"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def current_sources(depth: int) -> dict[str, list[int]]:
    current = read_json(OUTPUT_DIR / "keno8_current_fusion_recommendation.json")
    ming = read_json(base.PROJECT_ROOT / "reports/mingpan_prediction/keno8_prediction.json")
    ranked = [int(row["number"]) for row in current["ranked_top20"]]
    virtual = current["virtual_cover2x10"]["dan"] + current["virtual_cover2x10"]["tuo"]
    local_dt = current["local_mingpan_dantuo"]["dan"] + current["local_mingpan_dantuo"]["tuo"]
    source_map = {
        "local_ming_pool": ming["pool15"], "local_ming_pick": ming["play_suggestions"]["pick5"]["numbers"],
        "local_ming_dantuo": local_dt, "codex_target20": virtual, "codex_cover3x9": virtual,
        "codex_cover2x10": virtual, "codex_single_cover": current["single5_consensus"],
        "codex_single_fused": current["single5_consensus"], "codex_single_weighted": current["single5_consensus"],
        "codex_single_end2end": current["single5_consensus"], "pool_quant15": ranked,
        "pool_super15": ranked, "pool_cold15": ranked, "pool_stage1": ranked,
    }
    return {name: values[:depth] for name, values in source_map.items()}


def current_ranked(state: Any, cfg: Config) -> list[int]:
    return ranked_from_sources(state, len(state.periods), cfg, current_sources(cfg.depth))


def top_rows(rows: Sequence[Mapping[str, Any]], key: str, limit: int) -> list[dict[str, Any]]:
    return sorted((compact(row, key) for row in rows), key=lambda row: rank_key(row, key))[:limit]


def compact(row: Mapping[str, Any], key: str) -> dict[str, Any]:
    return {"name": row["config"]["name"], "config": row["config"], **row[key]}


def rank_key(row: Mapping[str, Any], key: str) -> tuple[Any, ...]:
    if key == "dantuo20":
        return -row["ge5"], -row["roi"], -row["avg"], row["name"]
    return -row["net"], -row["roi"], -row["avg"], row["name"]


def current_block(state: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    cfg = Config(**row["config"])
    ranked = current_ranked(state, cfg)
    return {"config": cfg.name, "pick5": ranked[:5], "pick10": ranked[:10], "dan": ranked[:2], "tuo": ranked[2:7]}


def model_notes() -> dict[str, Any]:
    return {
        "expert_weighting": "滚动窗口内按 exact/near1/near2 奖励给来源做 softmax 权重。",
        "kernel": "对每个专家号码做离散卷积，搜索 near1/near2/halo2/up/down。",
        "attention": "用历史同期开奖共现近似 self-attention，只加正 lift。",
        "cold50": "搜索 none/front/mid/hybrid 冷号排名段补权。",
        "leakage_policy": "第 t 期权重、共现、cold50 只读 t 之前数据。",
    }


def build_report() -> dict[str, Any]:
    state = make_state()
    rows = [evaluate_config(state, cfg) for cfg in build_configs()]
    best_pick5 = top_rows(rows, "pick5", 12)
    best_dantuo = top_rows(rows, "dantuo20", 12)
    return {
        "scope": [len(state.periods), state.periods[0], state.periods[-1]],
        "model": model_notes(),
        "search_space": len(rows),
        "top_pick5": best_pick5,
        "top_pick10": top_rows(rows, "pick10", 8),
        "top_dantuo20": best_dantuo,
        "current": {"pick5_net": current_block(state, best_pick5[0]), "dantuo20": current_block(state, best_dantuo[0])},
    }


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Attention-Bayes Kernel Search", "", f"- scope: {report['scope']}", f"- search_space: {report['search_space']}", ""]
    lines.extend(f"- {key}: {value}" for key, value in report["model"].items())
    lines.append("")
    append_current(lines, report["current"])
    append_rows(lines, "Top Pick5", report["top_pick5"])
    append_rows(lines, "Top Pick10", report["top_pick10"])
    append_rows(lines, "Top 20-yuan Dantuo", report["top_dantuo20"])
    return "\n".join(lines) + "\n"


def append_current(lines: list[str], current: Mapping[str, Any]) -> None:
    lines += ["## Current", "", f"- pick5_net: {current['pick5_net']}", f"- dantuo20: {current['dantuo20']}", ""]


def append_rows(lines: list[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines += [f"## {title}", "", "| name | n | avg | full/ge5/ge4/ge3 | net | roi |", "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['n']} | {row['avg']} | {row['full']}/{row['ge5']}/{row['ge4']}/{row['ge3']} | {row['net']} | {row['roi']} |")
    lines.append("")
