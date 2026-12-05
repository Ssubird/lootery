"""Stage94 - strategy-layer data augmentation via rolling-window bagging."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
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
from experiments.stage90_deep_bigplay_strategy import run as s90
from experiments.stage94_window_bagged_strategy.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v128_stage94_window_bagged_strategy_20260601"
WINDOWS = (40, 60, 80, 96, 120)
EPSILON = 1e-6


@dataclass(frozen=True)
class Stage94Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = s90.TRAIN_WINDOW


@dataclass(frozen=True)
class Rule:
    name: str
    metric: str
    aggregator: str
    threshold: float


@dataclass(frozen=True)
class StatCache:
    actions: tuple[str, ...]
    stake: np.ndarray
    net: np.ndarray
    no_top: np.ndarray
    positive: np.ndarray


@dataclass(frozen=True)
class RuleRun:
    data: s88.EvalData
    cache: StatCache
    eval_positions: Sequence[int]


@dataclass(frozen=True)
class ScoreInputs:
    no_top_roi: np.ndarray
    raw_roi: np.ndarray
    positive_rate: np.ndarray


@dataclass(frozen=True)
class ReportInput:
    config: Stage94Config
    data: s88.EvalData
    eval_positions: Sequence[int]
    selectors: Mapping[str, Mapping[str, Any]]
    comparisons: Mapping[str, Mapping[str, Any]]


def run(config: Stage94Config) -> dict[str, Any]:
    data, _ = s90.build_data(config)
    eval_positions = evaluation_positions(data, config)
    cache = build_cache(data)
    rule_run = RuleRun(data, cache, eval_positions)
    selectors = {rule.name: run_rule(rule_run, rule) for rule in rules()}
    comparisons = comparison_rows(data, eval_positions)
    payload = payload_for(ReportInput(config, data, eval_positions, selectors, comparisons))
    write_outputs(payload, config.output_dir)
    return payload


def evaluation_positions(data: s88.EvalData, config: Stage94Config) -> tuple[int, ...]:
    cfg = s88.Stage88Config(config.history_path, config.predict_path, config.output_dir, config.eval_periods, max(WINDOWS))
    return s88.last_eval_positions(data, cfg)


def build_cache(data: s88.EvalData) -> StatCache:
    actions = tuple(action.name for action in data.actions)
    stake = np.asarray([data.series[name]["stake"] for name in actions], dtype=np.float64)
    net = np.asarray([data.series[name]["net"] for name in actions], dtype=np.float64)
    no_top = np.asarray([data.series[name]["net_no_large_top"] for name in actions], dtype=np.float64)
    positive = (net > 0).astype(np.float64)
    return StatCache(actions, padded_cumsum(stake), padded_cumsum(net), padded_cumsum(no_top), padded_cumsum(positive))


def padded_cumsum(values: np.ndarray) -> np.ndarray:
    return np.cumsum(np.pad(values, ((0, 0), (1, 0))), axis=1)


def rules() -> tuple[Rule, ...]:
    return (
        Rule("bag_shrink_q25_t010", "shrink", "q25", 0.10),
        Rule("bag_no_top_q25_t020", "no_top", "q25", 0.20),
        Rule("bag_shrink_mean_t000", "shrink", "mean", 0.00),
        Rule("bag_shrink_mean_t020", "shrink", "mean", 0.20),
        Rule("bag_no_top_median_t002", "no_top", "median", 0.02),
    )


def run_rule(rule_run: RuleRun, rule: Rule) -> dict[str, Any]:
    selected = [(pos, choose_action(rule_run.cache, pos, rule)) for pos in rule_run.eval_positions]
    return s88.selection_summary(rule_run.data, selected, rule.name)


def choose_action(cache: StatCache, pos: int, rule: Rule) -> str:
    scores = window_scores(cache, pos, rule.metric)
    aggregated = aggregate(scores, rule.aggregator)
    best_idx = int(np.argmax(aggregated))
    if float(aggregated[best_idx]) <= rule.threshold:
        return "NO_BUY"
    return cache.actions[best_idx]


def window_scores(cache: StatCache, pos: int, metric: str) -> np.ndarray:
    values = []
    for window in WINDOWS:
        stake = window_sum(cache.stake, pos, window)
        no_top = window_sum(cache.no_top, pos, window)
        net = window_sum(cache.net, pos, window)
        positive_rate = window_sum(cache.positive, pos, window) / float(window)
        no_top_roi = divide_roi(no_top, stake)
        raw_roi = divide_roi(net, stake)
        values.append(metric_score(metric, ScoreInputs(no_top_roi, raw_roi, positive_rate)))
    return np.stack(values, axis=1)


def window_sum(cumulative: np.ndarray, pos: int, window: int) -> np.ndarray:
    return cumulative[:, pos] - cumulative[:, pos - window]


def divide_roi(numerator: np.ndarray, stake: np.ndarray) -> np.ndarray:
    return np.divide(numerator, stake, out=np.full_like(numerator, -1.0), where=stake > 0)


def metric_score(metric: str, inputs: ScoreInputs) -> np.ndarray:
    if metric == "no_top":
        return inputs.no_top_roi
    if metric == "shrink":
        return inputs.no_top_roi * np.sqrt(np.maximum(inputs.positive_rate, EPSILON))
    if metric == "blend":
        return inputs.no_top_roi + 0.20 * inputs.positive_rate
    if metric == "raw_guard":
        return inputs.raw_roi + 0.35 * inputs.no_top_roi
    raise ValueError(f"unknown metric: {metric}")


def aggregate(scores: np.ndarray, aggregator: str) -> np.ndarray:
    if aggregator == "mean":
        return scores.mean(axis=1)
    if aggregator == "median":
        return np.median(scores, axis=1)
    if aggregator == "q25":
        return np.quantile(scores, 0.25, axis=1)
    if aggregator == "max":
        return scores.max(axis=1)
    raise ValueError(f"unknown aggregator: {aggregator}")


def comparison_rows(data: s88.EvalData, eval_positions: Sequence[int]) -> dict[str, Any]:
    rows = {"NO_BUY": s88.fixed_action_summary(data, eval_positions, "NO_BUY")}
    rows["stage90_rolling_w96_no_large_top_roi"] = stage90_w96(data, eval_positions)
    return rows


def stage90_w96(data: s88.EvalData, eval_positions: Sequence[int]) -> dict[str, Any]:
    selected = []
    action_names = [action.name for action in data.actions]
    for pos in eval_positions:
        action = s88.choose_action(data, action_names, range(pos - s90.TRAIN_WINDOW, pos), "rolling_no_large_top_roi")
        selected.append((pos, action))
    return s88.selection_summary(data, selected, "stage90_rolling_w96_no_large_top_roi")


def payload_for(report: ReportInput) -> dict[str, Any]:
    return {
        "stage": "stage94_window_bagged_strategy",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "rolling-window bagging augments strategy evidence without synthetic draws",
        "config": config_payload(report.config, report.data),
        "data_scope": s88.data_scope(report.data.draws, report.data.period_indices, report.eval_positions),
        "selectors": report.selectors,
        "comparisons": report.comparisons,
        "random_null": s88.random_null_panel(report.data, report.eval_positions, report.selectors),
        "forward_shadow": forward_shadow(report.config, report.data, build_cache(report.data)),
        "verdict": verdict(report.selectors, report.comparisons),
    }


def config_payload(config: Stage94Config, data: s88.EvalData) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "ranking_sources": list(s90.RANKING_SOURCES),
        "plays": list(s90.PLAYS),
        "action_count": len(data.actions),
        "windows": list(WINDOWS),
        "rules": [rule.__dict__ for rule in rules()],
    }


def forward_shadow(config: Stage94Config, data: s88.EvalData, cache: StatCache) -> dict[str, Any]:
    rankings = s88.ranking_sources(data.matrix, data.cumulative, len(data.draws))
    rows = {
        rule.name: s88.forward_action_payload(data, rankings, choose_action(cache, len(data.period_indices), rule))
        for rule in rules()
    }
    return {"target": s88.load_target(config.predict_path), "selectors": rows}


def verdict(selectors: Mapping[str, Mapping[str, Any]], comparisons: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best = max(selectors.values(), key=lambda row: (float(row["no_large_top_roi"]), float(row["roi"])))
    stage90 = comparisons["stage90_rolling_w96_no_large_top_roi"]
    return {
        "production_allowed": False,
        "best_selector": best["name"],
        "best_roi": best["roi"],
        "best_net": best["total_net"],
        "best_no_large_top_roi": best["no_large_top_roi"],
        "beats_stage90_w96": bool(float(best["total_net"]) > float(stage90["total_net"])),
        "recommendation": "shadow_only; positive result is a tuned strategy-layer augmentation and needs forward archive",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage94_window_bagged_strategy_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage94_window_bagged_strategy_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage94Config:
    return Stage94Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
