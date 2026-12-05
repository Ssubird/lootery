"""Stage101 - reverse selected tickets into hit-rate pools."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from math import comb
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments.stage88_full80_strategy_policy import run as s88
from experiments.stage94_window_bagged_strategy import run as s94
from experiments.stage100_dual_model_xuan10_search import run as s100
from experiments.stage101_reverse_ticket_pool_hit_rate.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v135_stage101_reverse_ticket_pool_hit_rate_20260601"
POOL_TARGETS = (10, 12, 15, 20)
THRESHOLDS = (3, 4, 5, 6, 7, 8, 10)
NUMBER_UNIVERSE = 80
DRAW_SIZE = 20
YIELD_MODEL_NAME = "yield_only_xuan7"
YIELD_PLAY = "xuan7"
JACKPOT_PLAY = "xuan5"
JACKPOT_RULE = s100.JackpotRule("jackpot_tail_max_t+0.20", "tail", "max", 0.20)


@dataclass(frozen=True)
class Stage101Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = s100.s90.TRAIN_WINDOW


@dataclass(frozen=True)
class ActionPair:
    yield_action: str
    jackpot_action: str


@dataclass(frozen=True)
class PeriodPools:
    pos: int
    period: str
    actual: frozenset[int]
    pools: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True)
class StageContext:
    config: Stage101Config
    stage100: s100.StageContext
    rankings: Mapping[int, Mapping[str, tuple[int, ...]]]


@dataclass(frozen=True)
class FillRequest:
    pos: int
    base: Sequence[int]
    actions: Sequence[str]
    target: int


def run(config: Stage101Config) -> dict[str, Any]:
    with s100.full_play_space():
        data, _ = s100.s90.build_data(config)
        stage = s100.StageContext(
            config=config,
            data=data,
            eval_positions=eval_positions(data, config),
            indices=s100.s98.action_indices_by_play(data),
            stat_cache=s94.build_cache(data),
            tail_cache=s100.build_tail_cache(data),
            yield_rule=s94.rules()[s100.PRIMARY_RULE_INDEX],
        )
        context = StageContext(config, stage, ranking_cache(stage))
        payload = payload_for(context)
    write_outputs(payload, config.output_dir)
    return payload


def payload_for(context: StageContext) -> dict[str, Any]:
    rows = period_pool_rows(context)
    metrics = {name: pool_metrics(name, rows) for name in pool_names(rows)}
    return {
        "stage": "stage101_reverse_ticket_pool_hit_rate",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(context),
        "data_scope": s88.data_scope(context.stage100.data.draws, context.stage100.data.period_indices, context.stage100.eval_positions),
        "models": model_payload(context),
        "pool_metrics": metrics,
        "block_audit": block_audit(rows),
        "forward_pools": forward_pools(context),
        "verdict": verdict(metrics),
    }


def config_payload(context: StageContext) -> dict[str, Any]:
    return {
        "history_path": str(context.config.history_path),
        "predict_path": str(context.config.predict_path),
        "output_dir": str(context.config.output_dir),
        "pool_targets": list(POOL_TARGETS),
        "thresholds": list(THRESHOLDS),
    }


def model_payload(context: StageContext) -> dict[str, Any]:
    return {"yield_model": YIELD_MODEL_NAME, "jackpot_model": f"{JACKPOT_PLAY}::{JACKPOT_RULE.name}"}


def eval_positions(data: s88.EvalData, config: Stage101Config) -> tuple[int, ...]:
    return s94.evaluation_positions(data, config)


def ranking_cache(stage: s100.StageContext) -> dict[int, Mapping[str, tuple[int, ...]]]:
    positions = tuple(stage.eval_positions) + (len(stage.data.period_indices),)
    return {pos: s88.ranking_sources(stage.data.matrix, stage.data.cumulative, draw_index_for(stage, pos)) for pos in positions}


def draw_index_for(stage: s100.StageContext, pos: int) -> int:
    if pos < len(stage.data.period_indices):
        return stage.data.period_indices[pos]
    return len(stage.data.draws)


def period_pool_rows(context: StageContext) -> list[PeriodPools]:
    rows = []
    for pos in context.stage100.eval_positions:
        pair = selected_actions(context, pos)
        pools = pools_for_period(context, pos, pair)
        draw_index = context.stage100.data.period_indices[pos]
        draw = context.stage100.data.draws[draw_index]
        rows.append(PeriodPools(pos, draw.period, draw.numbers, pools))
    return rows


def selected_actions(context: StageContext, pos: int) -> ActionPair:
    return ActionPair(yield_action(context, pos), jackpot_action(context, pos))


def yield_action(context: StageContext, pos: int) -> str:
    action = s94.choose_action(context.stage100.stat_cache, pos, context.stage100.yield_rule)
    name = YIELD_MODEL_NAME
    if name == "yield_global":
        return action
    play = name.removeprefix("yield_only_")
    return action if action != "NO_BUY" and s100.action_play(context.stage100.data, action) == play else "NO_BUY"


def jackpot_action(context: StageContext, pos: int) -> str:
    request = s100.JackpotPickRequest(pos, context.stage100.indices[JACKPOT_PLAY], JACKPOT_RULE)
    return s100.choose_jackpot_action(context.stage100, request)


def pools_for_period(context: StageContext, pos: int, pair: ActionPair) -> dict[str, tuple[int, ...]]:
    yield_pool = action_pool(context, pos, pair.yield_action)
    jackpot_pool = action_pool(context, pos, pair.jackpot_action)
    dual = sorted_pool((*yield_pool, *jackpot_pool))
    rows = {"yield_ticket_pool": yield_pool, "jackpot_ticket_pool": jackpot_pool, "dual_ticket_union": dual}
    for target in POOL_TARGETS:
        rows[f"yield_fill{target}"] = filled_pool(context, FillRequest(pos, yield_pool, (pair.yield_action,), target))
        rows[f"jackpot_fill{target}"] = filled_pool(context, FillRequest(pos, jackpot_pool, (pair.jackpot_action,), target))
        rows[f"dual_fill{target}"] = filled_pool(context, FillRequest(pos, dual, (pair.yield_action, pair.jackpot_action), target))
    return rows


def action_pool(context: StageContext, pos: int, action_name: str) -> tuple[int, ...]:
    tickets = action_tickets(context, pos, action_name)
    return sorted_pool(number for ticket in tickets for number in ticket)


def action_tickets(context: StageContext, pos: int, action_name: str) -> tuple[tuple[int, ...], ...]:
    if action_name == "NO_BUY":
        return ()
    action = next(item for item in context.stage100.data.actions if item.name == action_name)
    return s88.build_tickets(context.rankings[pos][action.source], action.strategy)


def filled_pool(context: StageContext, request: FillRequest) -> tuple[int, ...]:
    if not request.base:
        return ()
    numbers = list(sorted_pool(request.base))
    for number in fill_order(context, request.pos, request.actions):
        if len(numbers) >= request.target:
            break
        if number not in numbers:
            numbers.append(int(number))
    return tuple(sorted(numbers[: request.target]))


def fill_order(context: StageContext, pos: int, actions: Sequence[str]) -> tuple[int, ...]:
    sources = tuple(action_source(context, action) for action in actions if action != "NO_BUY")
    ordered = []
    for source in (*sources, "blend_cold_gap", "cold_w30", "prev_draw"):
        ordered.extend(context.rankings[pos][source])
    return tuple(dict.fromkeys(int(number) for number in ordered))


def action_source(context: StageContext, action_name: str) -> str:
    return next(item.source for item in context.stage100.data.actions if item.name == action_name)


def sorted_pool(numbers: Any) -> tuple[int, ...]:
    return tuple(sorted({int(number) for number in numbers}))


def pool_names(rows: Sequence[PeriodPools]) -> tuple[str, ...]:
    return tuple(rows[0].pools) if rows else ()


def pool_metrics(name: str, rows: Sequence[PeriodPools]) -> dict[str, Any]:
    samples = [sample_for(row, name) for row in rows]
    active = [sample for sample in samples if sample["size"] > 0]
    hits = np.asarray([sample["hits"] for sample in active], dtype=np.float64)
    sizes = np.asarray([sample["size"] for sample in active], dtype=np.float64)
    return {
        "name": name,
        "periods": len(samples),
        "active_periods": len(active),
        "avg_pool_size": round(float(sizes.mean()), 6) if len(active) else 0.0,
        "avg_hits_active": round(float(hits.mean()), 6) if len(active) else 0.0,
        "random_expected_hits": round(float(sizes.mean() * DRAW_SIZE / NUMBER_UNIVERSE), 6) if len(active) else 0.0,
        "hit_lift": hit_lift(hits, sizes),
        "max_hits": int(hits.max(initial=0.0)) if len(active) else 0,
        **threshold_metrics(hits, sizes),
    }


def sample_for(row: PeriodPools, name: str) -> dict[str, int]:
    pool = row.pools[name]
    return {"size": len(pool), "hits": len(set(pool) & row.actual)}


def hit_lift(hits: np.ndarray, sizes: np.ndarray) -> float:
    if not len(hits):
        return 0.0
    expected = sizes * DRAW_SIZE / NUMBER_UNIVERSE
    return round(float(np.mean(hits - expected)), 6)


def threshold_metrics(hits: np.ndarray, sizes: np.ndarray) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for threshold in THRESHOLDS:
        count = int(np.sum(hits >= threshold)) if len(hits) else 0
        rows[f"ge{threshold}_active"] = count
        rows[f"ge{threshold}_rate_active"] = round(count / len(hits), 6) if len(hits) else 0.0
        rows[f"random_ge{threshold}_rate"] = random_ge_rate(sizes, threshold)
    return rows


def random_ge_rate(sizes: np.ndarray, threshold: int) -> float:
    if not len(sizes):
        return 0.0
    probs = [hypergeom_ge(int(size), threshold) for size in sizes]
    return round(float(np.mean(probs)), 6)


def hypergeom_ge(pool_size: int, threshold: int) -> float:
    denom = comb(NUMBER_UNIVERSE, pool_size)
    max_hits = min(pool_size, DRAW_SIZE)
    total = 0
    for hits in range(threshold, max_hits + 1):
        total += comb(DRAW_SIZE, hits) * comb(NUMBER_UNIVERSE - DRAW_SIZE, pool_size - hits)
    return float(total / denom)


def block_audit(rows: Sequence[PeriodPools]) -> dict[str, list[dict[str, Any]]]:
    selected = ("yield_ticket_pool", "jackpot_ticket_pool", "dual_ticket_union", "dual_fill10", "dual_fill12", "dual_fill20")
    return {name: block_rows(rows, name) for name in selected}


def block_rows(rows: Sequence[PeriodPools], name: str) -> list[dict[str, Any]]:
    blocks = []
    for start in range(0, len(rows), 60):
        chunk = rows[start : start + 60]
        summary = pool_metrics(name, chunk)
        blocks.append({**summary, "block": len(blocks) + 1, "first_period": chunk[0].period, "last_period": chunk[-1].period})
    return blocks


def forward_pools(context: StageContext) -> dict[str, Any]:
    pos = len(context.stage100.data.period_indices)
    pair = selected_actions(context, pos)
    pools = pools_for_period(context, pos, pair)
    selected = (
        "yield_ticket_pool",
        "jackpot_ticket_pool",
        "dual_ticket_union",
        "yield_fill15",
        "jackpot_fill15",
        "dual_fill10",
        "dual_fill12",
        "dual_fill15",
        "dual_fill20",
    )
    return {name: {"size": len(pools[name]), "numbers": list(pools[name])} for name in selected}


def verdict(metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    candidates = [row for row in metrics.values() if int(row["active_periods"]) > 0]
    best = max(candidates, key=lambda row: (float(row["hit_lift"]), float(row["avg_hits_active"])))
    helped = float(best["hit_lift"]) > 0.0
    return {
        "best_pool": best["name"],
        "best_lift": best["hit_lift"],
        "reverse_pool_helped": bool(helped),
        "recommendation": recommendation(best),
    }


def recommendation(best: Mapping[str, Any]) -> str:
    if float(best["hit_lift"]) <= 0.0:
        return "reverse ticket pools did not beat random hit expectation"
    if "_fill" in str(best["name"]):
        return "selected-ticket pool plus ranking fill improves coverage; use as pool-layer shadow, not direct ROI proof"
    return "raw selected-ticket pool carries positive coverage signal but remains too small for broad hit-rate optimization"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage101_reverse_ticket_pool_hit_rate_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage101_reverse_ticket_pool_hit_rate_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage101Config:
    return Stage101Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
