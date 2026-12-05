"""Stage100 - dual yield/jackpot search with xuan10 included."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.roi import PLAY_SIZE
from experiments.stage88_full80_strategy_policy import run as s88
from experiments.stage90_deep_bigplay_strategy import run as s90
from experiments.stage94_window_bagged_strategy import run as s94
from experiments.stage98_play_stratified_search import run as s98
from experiments.stage100_dual_model_xuan10_search.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v134_stage100_dual_model_xuan10_search_20260601"
FULL_PLAYS = ("xuan2", "xuan3", "xuan4", "xuan5", "xuan6", "xuan7", "xuan8", "xuan9", "xuan10")
JACKPOT_PLAYS = ("xuan5", "xuan6", "xuan7", "xuan8", "xuan9", "xuan10")
PRIMARY_RULE_INDEX = 0
EPSILON = 1e-6


@dataclass(frozen=True)
class Stage100Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = s90.TRAIN_WINDOW


@dataclass(frozen=True)
class JackpotRule:
    name: str
    metric: str
    aggregator: str
    threshold: float


@dataclass(frozen=True)
class TailCache:
    actions: tuple[str, ...]
    plays: tuple[str, ...]
    stake: np.ndarray
    net: np.ndarray
    no_top: np.ndarray
    high_tier: np.ndarray
    large_top: np.ndarray
    exact_top: np.ndarray


@dataclass(frozen=True)
class StageContext:
    config: Stage100Config
    data: s88.EvalData
    eval_positions: Sequence[int]
    indices: Mapping[str, Sequence[int]]
    stat_cache: s94.StatCache
    tail_cache: TailCache
    yield_rule: s94.Rule


@dataclass(frozen=True)
class JackpotPickRequest:
    pos: int
    indices: Sequence[int]
    rule: JackpotRule


@dataclass(frozen=True)
class JackpotMetricInput:
    raw: np.ndarray
    stable: np.ndarray
    high_rate: np.ndarray
    large_rate: np.ndarray


@contextmanager
def full_play_space() -> Iterator[None]:
    old_plays = s90.PLAYS
    try:
        s90.PLAYS = FULL_PLAYS
        yield
    finally:
        s90.PLAYS = old_plays


def run(config: Stage100Config) -> dict[str, Any]:
    with full_play_space():
        data, _ = s90.build_data(config)
        context = StageContext(
            config=config,
            data=data,
            eval_positions=s94.evaluation_positions(data, config),
            indices=s98.action_indices_by_play(data),
            stat_cache=s94.build_cache(data),
            tail_cache=build_tail_cache(data),
            yield_rule=s94.rules()[PRIMARY_RULE_INDEX],
        )
        payload = payload_for(context)
    write_outputs(payload, config.output_dir)
    return payload


def payload_for(context: StageContext) -> dict[str, Any]:
    yield_model = yield_panel(context)
    jackpot_model = jackpot_panel(context)
    return {
        "stage": "stage100_dual_model_xuan10_search",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(context),
        "data_scope": s88.data_scope(context.data.draws, context.data.period_indices, context.eval_positions),
        "action_inventory": s98.action_inventory(context.data, context.indices),
        "yield_model": yield_model,
        "jackpot_model": jackpot_model,
        "forward_models": forward_models(context, yield_model, jackpot_model),
        "verdict": verdict(yield_model, jackpot_model),
    }


def config_payload(context: StageContext) -> dict[str, Any]:
    return {
        "history_path": str(context.config.history_path),
        "predict_path": str(context.config.predict_path),
        "output_dir": str(context.config.output_dir),
        "ranking_sources": list(s90.RANKING_SOURCES),
        "plays": list(FULL_PLAYS),
        "jackpot_plays": list(JACKPOT_PLAYS),
        "action_count": len(context.data.actions),
        "windows": list(s94.WINDOWS),
        "yield_rule": context.yield_rule.__dict__,
        "top_prize_note": "xuan9/xuan10 floating exact top prizes are encoded as 0; fixed lower top tiers are still evaluated",
    }


def yield_panel(context: StageContext) -> dict[str, Any]:
    global_rows = [(pos, s94.choose_action(context.stat_cache, pos, context.yield_rule)) for pos in context.eval_positions]
    portfolios = {"yield_global": s88.selection_summary(context.data, global_rows, "yield_global")}
    for play in FULL_PLAYS:
        filtered = s98.filter_rows_by_play(context.data, global_rows, play)
        portfolios[f"yield_only_{play}"] = s88.selection_summary(context.data, filtered, f"yield_only_{play}")
    best = max(portfolios.values(), key=lambda row: (float(row["total_net"]), float(row["no_large_top_roi"])))
    return {"portfolios": portfolios, "best_portfolio": best, "block_audit": block_for_yield(context, global_rows, best)}


def block_for_yield(context: StageContext, global_rows: Sequence[tuple[int, str]], best: Mapping[str, Any]) -> list[dict[str, Any]]:
    play = str(best["name"]).removeprefix("yield_only_")
    rows = s98.filter_rows_by_play(context.data, global_rows, play) if best["name"] != "yield_global" else list(global_rows)
    return s98.block_rows(context.data, rows)


def build_tail_cache(data: s88.EvalData) -> TailCache:
    actions = tuple(action.name for action in data.actions)
    plays = tuple(action.strategy.play for action in data.actions)
    best_hits = np.asarray([data.series[name]["best_hits"] for name in actions], dtype=np.float64)
    return TailCache(
        actions=actions,
        plays=plays,
        stake=padded([data.series[name]["stake"] for name in actions]),
        net=padded([data.series[name]["net"] for name in actions]),
        no_top=padded([data.series[name]["net_no_large_top"] for name in actions]),
        high_tier=padded(high_tier_mask(plays, best_hits)),
        large_top=padded(large_top_mask(data, actions)),
        exact_top=padded(exact_top_mask(plays, best_hits)),
    )


def padded(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return np.cumsum(np.pad(array, ((0, 0), (1, 0))), axis=1)


def high_tier_mask(plays: Sequence[str], best_hits: np.ndarray) -> np.ndarray:
    thresholds = {"xuan5": 5, "xuan6": 6, "xuan7": 6, "xuan8": 7, "xuan9": 8, "xuan10": 9}
    rows = [best_hits[index] >= thresholds.get(play, 99) for index, play in enumerate(plays)]
    return np.asarray(rows, dtype=np.float64)


def large_top_mask(data: s88.EvalData, actions: Sequence[str]) -> np.ndarray:
    rows = []
    for name in actions:
        net = np.asarray(data.series[name]["net"], dtype=np.float64)
        no_top = np.asarray(data.series[name]["net_no_large_top"], dtype=np.float64)
        rows.append((net - no_top) > 0.0)
    return np.asarray(rows, dtype=np.float64)


def exact_top_mask(plays: Sequence[str], best_hits: np.ndarray) -> np.ndarray:
    rows = [best_hits[index] >= PLAY_SIZE[play] for index, play in enumerate(plays)]
    return np.asarray(rows, dtype=np.float64)


def jackpot_panel(context: StageContext) -> dict[str, Any]:
    rows = [jackpot_summary(context, play, rule) for play in JACKPOT_PLAYS for rule in jackpot_rules()]
    top = sorted(rows, key=lambda row: (-float(row["total_net"]), -float(row["roi"])))[:12]
    best = top[0]
    selected = jackpot_selection(context, best["play"], JackpotRule(**best["rule"]))
    return {
        "top_rules": top,
        "best_rule": best,
        "best_block_audit": s98.block_rows(context.data, selected),
        "by_play_best": by_play_best(rows),
    }


def jackpot_rules() -> tuple[JackpotRule, ...]:
    rows = []
    for metric in ("raw", "raw_guard", "tail"):
        for aggregator in ("q25", "mean", "max"):
            for threshold in (-0.2, 0.0, 0.05, 0.10, 0.20, 0.40):
                name = f"jackpot_{metric}_{aggregator}_t{threshold:+.2f}"
                rows.append(JackpotRule(name, metric, aggregator, threshold))
    return tuple(rows)


def jackpot_summary(context: StageContext, play: str, rule: JackpotRule) -> dict[str, Any]:
    selected = jackpot_selection(context, play, rule)
    summary = s88.selection_summary(context.data, selected, rule.name)
    return {**summary, **tail_metrics(context, selected), "play": play, "rule": rule.__dict__}


def jackpot_selection(context: StageContext, play: str, rule: JackpotRule) -> list[tuple[int, str]]:
    indices = context.indices[play]
    return [(pos, choose_jackpot_action(context, JackpotPickRequest(pos, indices, rule))) for pos in context.eval_positions]


def choose_jackpot_action(context: StageContext, request: JackpotPickRequest) -> str:
    scores = jackpot_scores(context.tail_cache, request.pos, request.rule)
    local = np.asarray(tuple(request.indices), dtype=np.int64)
    best_idx = int(local[int(np.argmax(scores[local]))])
    return context.tail_cache.actions[best_idx] if float(scores[best_idx]) > request.rule.threshold else "NO_BUY"


def jackpot_scores(cache: TailCache, pos: int, rule: JackpotRule) -> np.ndarray:
    rows = []
    for window in s94.WINDOWS:
        stake = window_sum(cache.stake, pos, window)
        raw = divide(window_sum(cache.net, pos, window), stake)
        stable = divide(window_sum(cache.no_top, pos, window), stake)
        high_rate = window_sum(cache.high_tier, pos, window) / float(window)
        large_rate = window_sum(cache.large_top, pos, window) / float(window)
        rows.append(jackpot_metric(rule.metric, JackpotMetricInput(raw, stable, high_rate, large_rate)))
    return s94.aggregate(np.stack(rows, axis=1), rule.aggregator)


def window_sum(cumulative: np.ndarray, pos: int, window: int) -> np.ndarray:
    return cumulative[:, pos] - cumulative[:, pos - window]


def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full_like(numerator, -1.0), where=denominator > EPSILON)


def jackpot_metric(metric: str, values: JackpotMetricInput) -> np.ndarray:
    if metric == "raw":
        return values.raw
    if metric == "raw_guard":
        return values.raw + 0.35 * values.stable
    if metric == "tail":
        return np.maximum(values.raw, 0.0) * np.sqrt(np.maximum(values.high_rate, EPSILON)) + 0.10 * values.large_rate
    raise ValueError(f"unknown jackpot metric: {metric}")


def tail_metrics(context: StageContext, selected: Sequence[tuple[int, str]]) -> dict[str, Any]:
    high = large = exact = 0
    surplus = 0.0
    for pos, action in selected:
        if action == "NO_BUY":
            continue
        play = action_play(context.data, action)
        best = float(context.data.series[action]["best_hits"][pos])
        delta = float(context.data.series[action]["net"][pos]) - float(context.data.series[action]["net_no_large_top"][pos])
        high += int(best >= high_threshold(play))
        exact += int(best >= PLAY_SIZE[play])
        large += int(delta > 0.0)
        surplus += max(delta, 0.0)
    return {"high_tier_events": high, "large_top_events": large, "exact_top_events": exact, "large_top_surplus": round(surplus, 4)}


def action_play(data: s88.EvalData, action: str) -> str:
    return next(item.strategy.play for item in data.actions if item.name == action)


def high_threshold(play: str) -> int:
    return {"xuan5": 5, "xuan6": 6, "xuan7": 6, "xuan8": 7, "xuan9": 8, "xuan10": 9}.get(play, 99)


def by_play_best(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {play: max((row for row in rows if row["play"] == play), key=lambda row: float(row["total_net"])) for play in JACKPOT_PLAYS}


def forward_models(context: StageContext, yield_model: Mapping[str, Any], jackpot_model: Mapping[str, Any]) -> dict[str, Any]:
    rankings = s88.ranking_sources(context.data.matrix, context.data.cumulative, len(context.data.draws))
    return {
        "yield_model": s88.forward_action_payload(context.data, rankings, forward_yield_action(context, yield_model)),
        "jackpot_model": s88.forward_action_payload(context.data, rankings, forward_jackpot_action(context, jackpot_model)),
    }


def forward_yield_action(context: StageContext, model: Mapping[str, Any]) -> str:
    action = s94.choose_action(context.stat_cache, len(context.data.period_indices), context.yield_rule)
    name = str(model["best_portfolio"]["name"])
    if name == "yield_global":
        return action
    play = name.removeprefix("yield_only_")
    return action if action != "NO_BUY" and action_play(context.data, action) == play else "NO_BUY"


def forward_jackpot_action(context: StageContext, model: Mapping[str, Any]) -> str:
    rule = JackpotRule(**model["best_rule"]["rule"])
    play = str(model["best_rule"]["play"])
    request = JackpotPickRequest(len(context.data.period_indices), context.indices[play], rule)
    return choose_jackpot_action(context, request)


def verdict(yield_model: Mapping[str, Any], jackpot_model: Mapping[str, Any]) -> dict[str, Any]:
    jackpot = jackpot_model["best_rule"]
    xuan10_selected = any(row["play"] == "xuan10" for row in jackpot_model["top_rules"][:5])
    return {
        "yield_model": yield_model["best_portfolio"]["name"],
        "jackpot_model": f"{jackpot['play']}::{jackpot['name']}",
        "xuan10_selected": bool(xuan10_selected),
        "recommendation": recommendation(yield_model, jackpot),
    }


def recommendation(yield_model: Mapping[str, Any], jackpot: Mapping[str, Any]) -> str:
    if float(jackpot["no_large_top_roi"]) < 0.0:
        return "keep yield and jackpot models separate; jackpot signal is raw-tail positive but unstable after top-prize removal"
    if str(yield_model["best_portfolio"]["name"]) != "yield_global":
        return "yield model should use play-gated routing while jackpot remains shadow-audited"
    return "full play expansion did not beat the yield router"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage100_dual_model_xuan10_search_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage100_dual_model_xuan10_search_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage100Config:
    return Stage100Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
