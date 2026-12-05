#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fuse the main-chain pool with the state-native pool."""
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
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence
import experiment_playtype_profit as profit
from attention_bayes_kernel_core import Config, cold_rank, make_state, ranked_from_sources, ranked_numbers
from attention_bayes_kernel_report import current_sources
from experiment_structured_attention_tickets import dantuo_from_pattern
from state_native_selector_core import NativeConfig, Snapshot, build_snapshots, rank_ticket, row_numbers
PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
REPORT_JSON = OUTPUT_DIR / "keno8_main_state_pool_fusion.json"
REPORT_MD = OUTPUT_DIR / "keno8_main_state_pool_fusion.md"
PICK_SIZE = 5
COLD_WINDOW = 50
DEPTH = 20
DANTUO_NOTE_COUNT = 10
@dataclass(frozen=True)
class BlendConfig:
    main_weight: float
    state_weight: float
    cold_weight: float
    structured_weight: float
    state_quota: int
    cold_quota: int
@dataclass(frozen=True)
class ModelConfigs:
    main_pick: Config
    main_dt: Config
    state_pick_att: Config
    state_pick_native: NativeConfig
    state_dt_att: Config
    state_dt_native: NativeConfig
    structured: Config
    structured_pattern: str
@dataclass(frozen=True)
class PeriodPools:
    actual: frozenset[int]
    main_pick: tuple[int, ...]
    main_dt: tuple[int, ...]
    state_pick: tuple[int, ...]
    state_dt: tuple[int, ...]
    cold20: tuple[int, ...]
    structured: tuple[int, ...]
@dataclass(frozen=True)
class PoolContext:
    rows: Sequence[Mapping[str, Any]]
    snapshots: Sequence[Snapshot]
    positions: Mapping[str, int]
    state: Any
    cfgs: ModelConfigs
@dataclass(frozen=True)
class PayloadContext:
    state: Any
    current: PeriodPools
def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))
def raw_rows() -> list[dict[str, Any]]:
    rows = read_json(PROJECT_ROOT / "data/raw/keno8_history.json")
    return sorted(rows, key=lambda row: int(row["period"]))
def raw_index(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {str(row["period"]): index for index, row in enumerate(rows)}
def config_lookup(report: Mapping[str, Any]) -> dict[str, Config]:
    rows = report["top_pick5"] + report["top_dantuo20"] + report["top_pick10"]
    return {row["config"]["name"]: Config(**row["config"]) for row in rows}
def model_configs() -> ModelConfigs:
    att = read_json(OUTPUT_DIR / "keno8_attention_bayes_kernel.json")
    state = read_json(OUTPUT_DIR / "keno8_state_native_selector.json")
    structured = read_json(OUTPUT_DIR / "keno8_structured_attention_tickets.json")
    lookup = config_lookup(att)
    row = structured["top_dantuo"][0]
    return ModelConfigs(
        Config(**att["top_pick5"][0]["config"]),
        Config(**att["top_dantuo20"][0]["config"]),
        Config(**state["best_pick5"]["att_config_obj"]),
        NativeConfig(**state["best_pick5"]["config"]),
        Config(**state["best_dantuo20"]["att_config_obj"]),
        NativeConfig(**state["best_dantuo20"]["config"]),
        lookup[row["config"]],
        row["pattern"],
    )
def precompute_pools() -> tuple[Any, list[PeriodPools], PeriodPools]:
    rows = raw_rows()
    ctx = PoolContext(rows, build_snapshots(rows), raw_index(rows), make_state(), model_configs())
    points = [period_pool(ctx, i) for i in range(start_index(ctx.cfgs), len(ctx.state.periods))]
    current = current_pool(ctx.snapshots[-1], ctx.state, ctx.cfgs)
    return ctx.state, points, current
def start_index(cfgs: ModelConfigs) -> int:
    windows = [cfgs.main_pick.window, cfgs.main_dt.window, cfgs.state_pick_att.window, cfgs.state_dt_att.window, cfgs.structured.window]
    return max(COLD_WINDOW, *windows)
def period_pool(ctx: PoolContext, index: int) -> PeriodPools:
    raw_pos = ctx.positions[ctx.state.periods[index]]
    snap = ctx.snapshots[raw_pos]
    main_pick = ranked_numbers(ctx.state, index, ctx.cfgs.main_pick)
    main_dt = ranked_numbers(ctx.state, index, ctx.cfgs.main_dt)
    state_pick = rank_ticket(snap, ranked_numbers(ctx.state, index, ctx.cfgs.state_pick_att), ctx.cfgs.state_pick_native)
    state_dt = rank_ticket(snap, ranked_numbers(ctx.state, index, ctx.cfgs.state_dt_att), ctx.cfgs.state_dt_native)
    structured = flat_structured(main_dt, cold_rank(ctx.state, index), ctx.cfgs.structured_pattern)
    return PeriodPools(row_numbers(ctx.rows[raw_pos]), tuple(main_pick), tuple(main_dt), tuple(state_pick), tuple(state_dt), snap.cold20, tuple(structured))
def current_pool(snapshot: Snapshot, state: Any, cfgs: ModelConfigs) -> PeriodPools:
    main_pick = current_ranked(state, cfgs.main_pick)
    main_dt = current_ranked(state, cfgs.main_dt)
    state_pick = rank_ticket(snapshot, current_ranked(state, cfgs.state_pick_att), cfgs.state_pick_native)
    state_dt = rank_ticket(snapshot, current_ranked(state, cfgs.state_dt_att), cfgs.state_dt_native)
    structured = flat_structured(main_dt, cold_rank(state, len(state.periods)), cfgs.structured_pattern)
    return PeriodPools(frozenset(), tuple(main_pick), tuple(main_dt), tuple(state_pick), tuple(state_dt), snapshot.cold20, tuple(structured))
def current_ranked(state: Any, cfg: Config) -> list[int]:
    return ranked_from_sources(state, len(state.periods), cfg, current_sources(cfg.depth))
def flat_structured(ranked: Sequence[int], cold: Sequence[int], pattern: str) -> list[int]:
    dan, tuo = dantuo_from_pattern(ranked, cold, pattern)
    return unique(list(dan) + list(tuo))
def unique(values: Sequence[int]) -> list[int]:
    result: list[int] = []
    for value in values:
        number = int(value)
        if number not in result:
            result.append(number)
    return result
def config_grid() -> list[BlendConfig]:
    rows: list[BlendConfig] = []
    for main in (0.8, 1.1, 1.4, 1.7):
        for state in (0.4, 0.8, 1.2, 1.6):
            for cold in (0.0, 0.35, 0.7):
                for structured in (0.0, 0.55, 0.9):
                    for sq in (0, 1, 2):
                        for cq in (0, 1):
                            rows.append(BlendConfig(main, state, cold, structured, sq, cq))
    return rows
def rank_pool(pool: PeriodPools, cfg: BlendConfig) -> list[int]:
    scores: defaultdict[int, float] = defaultdict(float)
    add_rank(scores, pool.main_pick, cfg.main_weight)
    add_rank(scores, pool.main_dt, cfg.main_weight * 1.15)
    add_rank(scores, pool.state_pick, cfg.state_weight)
    add_rank(scores, pool.state_dt, cfg.state_weight * 1.1)
    add_rank(scores, pool.cold20, cfg.cold_weight)
    add_rank(scores, pool.structured, cfg.structured_weight)
    return sorted(range(1, 81), key=lambda number: (-scores[number], number))
def add_rank(scores: defaultdict[int, float], values: Sequence[int], weight: float) -> None:
    for rank, number in enumerate(values[:DEPTH]):
        scores[int(number)] += weight * (DEPTH - rank) / DEPTH
def ticket_from_pool(pool: PeriodPools, cfg: BlendConfig) -> list[int]:
    ranked = rank_pool(pool, cfg)
    forced = force_numbers(ranked, pool.state_dt, cfg.state_quota)
    forced = unique(forced + force_numbers(ranked, pool.cold20, cfg.cold_quota))
    return fill_ticket(forced, ranked)
def force_numbers(ranked: Sequence[int], source: Sequence[int], quota: int) -> list[int]:
    source_set = set(source[:10])
    return [number for number in ranked if number in source_set][:quota]
def fill_ticket(ticket: Sequence[int], ranked: Sequence[int]) -> list[int]:
    result = unique(list(ticket))
    for number in ranked:
        if number not in result:
            result.append(number)
        if len(result) == PICK_SIZE:
            return result
    raise ValueError("cannot fill pick5")
def dantuo_from_ranked(ranked: Sequence[int]) -> tuple[list[int], list[int]]:
    return list(ranked[:2]), list(ranked[2:7])
def evaluate(points: Sequence[PeriodPools], cfg: BlendConfig) -> dict[str, Any]:
    pick_hits: list[int] = []
    pack_hits: list[int] = []
    pack_payouts: list[float] = []
    for pool in points:
        ticket = ticket_from_pool(pool, cfg)
        pick_hits.append(len(set(ticket) & pool.actual))
        best, payout = dantuo_result(rank_pool(pool, cfg), pool.actual)
        pack_hits.append(best)
        pack_payouts.append(payout)
    return {"config": asdict(cfg), "pick5": metric_pick(pick_hits), "dantuo20": metric_pack(pack_hits, pack_payouts)}
def dantuo_result(ranked: Sequence[int], actual: frozenset[int]) -> tuple[int, float]:
    dan, tuo = dantuo_from_ranked(ranked)
    tickets = [dan + list(combo) for combo in itertools.combinations(tuo, 3)]
    hits = [len(set(ticket) & actual) for ticket in tickets]
    payout = sum(profit.PAYOUTS[PICK_SIZE].get(hit, 0.0) for hit in hits)
    return max(hits), payout
def metric_pick(hits: Sequence[int]) -> dict[str, Any]:
    payouts = [profit.PAYOUTS[PICK_SIZE].get(hit, 0.0) for hit in hits]
    return metric(hits, payouts, profit.NOTE_COST * len(hits))
def metric_pack(hits: Sequence[int], payouts: Sequence[float]) -> dict[str, Any]:
    return metric(hits, payouts, profit.NOTE_COST * DANTUO_NOTE_COUNT * len(hits))
def metric(hits: Sequence[int], payouts: Sequence[float], cost: float) -> dict[str, Any]:
    payout = sum(payouts)
    return {"n": len(hits), "avg": round(mean(hits), 4), "ge3": sum(h >= 3 for h in hits), "ge4": sum(h >= 4 for h in hits), "ge5": sum(h >= 5 for h in hits), "payout": round(payout, 2), "cost": round(cost, 2), "net": round(payout - cost, 2), "roi": round(payout / cost, 4), "exact": dict(Counter(hits))}
def build_report() -> dict[str, Any]:
    state, points, current = precompute_pools()
    results = [evaluate(points, cfg) for cfg in config_grid()]
    best_pick = best_row(results, "pick5", ("avg", "ge5", "roi"))
    best_pack = best_row(results, "dantuo20", ("ge5", "roi", "avg"))
    return payload(PayloadContext(state, current), best_pick, best_pack)
def best_row(rows: Sequence[Mapping[str, Any]], key: str, fields: Sequence[str]) -> dict[str, Any]:
    return dict(sorted(rows, key=lambda row: tuple(-row[key][field] for field in fields))[0])
def payload(ctx: PayloadContext, pick: Mapping[str, Any], pack: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "scope": [len(ctx.state.periods), ctx.state.periods[0], ctx.state.periods[-1]],
        "model": model_notes(),
        "current_sources": current_sources_block(ctx.current),
        "best_pick5": compact(pick, "pick5"),
        "best_dantuo20": compact(pack, "dantuo20"),
        "current": {"pick5": ticket_from_pool(ctx.current, BlendConfig(**pick["config"])), "dantuo20": current_dantuo(ctx.current, pack)},
    }
def current_sources_block(current: PeriodPools) -> dict[str, list[int]]:
    return {name: list(getattr(current, name)[:10]) for name in ("main_pick", "main_dt", "state_pick", "state_dt", "cold20", "structured")}
def compact(row: Mapping[str, Any], key: str) -> dict[str, Any]:
    return {"config": row["config"], **row[key]}
def current_dantuo(current: PeriodPools, pack: Mapping[str, Any]) -> dict[str, list[int]]:
    ranked = rank_pool(current, BlendConfig(**pack["config"]))
    dan, tuo = dantuo_from_ranked(ranked)
    return {"dan": dan, "tuo": tuo, "pick5": ranked[:5]}
def model_notes() -> dict[str, str]:
    return {
        "architecture": "主链池与状态池逐期合并为号码级分数，再直接产出票。",
        "main_pool": "Attention-Bayes收益选5、Attention-Bayes胆拖、冷锚结构票。",
        "state_pool": "State-native pick/dantuo 排名、Cold50 cold20 状态池。",
        "parameters": "main/state/cold/structured 为池子权重；state_quota/cold_quota 强制最终票保留状态/冷号代表。",
    }
def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")
def format_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Keno8 Main-State Pool Fusion", "", f"- scope: {report['scope']}", ""]
    lines.extend(f"- {key}: {value}" for key, value in report["model"].items())
    lines += ["", "## Current", "", json.dumps(report["current"], ensure_ascii=False), "", "## Current Source Pools", "", json.dumps(report["current_sources"], ensure_ascii=False, indent=2), ""]
    append_row(lines, "Best Pick5", report["best_pick5"])
    append_row(lines, "Best Dantuo20", report["best_dantuo20"])
    return "\n".join(lines) + "\n"
def append_row(lines: list[str], title: str, row: Mapping[str, Any]) -> None:
    keys = ["n", "avg", "ge5", "ge4", "ge3", "payout", "cost", "net", "roi"]
    lines += [f"## {title}", "", f"- config: {row['config']}", "", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines.append("| " + " | ".join(str(row[key]) for key in keys) + " |")
def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
