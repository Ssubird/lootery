"""Stage95 - weighted rolling-window evidence augmentation."""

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
from experiments.stage94_window_bagged_strategy import run as s94
from experiments.stage95_weighted_window_bagging.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v129_stage95_weighted_window_bagging_20260601"
WINDOWS = (30, 40, 60, 80, 96, 120)
WINDOW_WEIGHTS = (0.24, 0.22, 0.18, 0.15, 0.12, 0.09)
EPSILON = 1e-6
QUANTILE_20 = 0.20
QUANTILE_25 = 0.25
QUANTILE_33 = 0.33


@dataclass(frozen=True)
class Stage95Config:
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
class ReportInput:
    config: Stage95Config
    data: s88.EvalData
    eval_positions: Sequence[int]
    selectors: Mapping[str, Mapping[str, Any]]
    comparisons: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class RuleRun:
    data: s88.EvalData
    cache: s94.StatCache
    eval_positions: Sequence[int]


@dataclass(frozen=True)
class ScoreInputs:
    no_top_roi: np.ndarray
    raw_roi: np.ndarray
    positive_rate: np.ndarray


def run(config: Stage95Config) -> dict[str, Any]:
    data, _ = s90.build_data(config)
    eval_positions = evaluation_positions(data, config)
    cache = s94.build_cache(data)
    rule_run = RuleRun(data, cache, eval_positions)
    selectors = {rule.name: run_rule(rule_run, rule) for rule in rules()}
    comparisons = comparison_rows(data, eval_positions)
    payload = payload_for(ReportInput(config, data, eval_positions, selectors, comparisons))
    write_outputs(payload, config.output_dir)
    return payload


def evaluation_positions(data: s88.EvalData, config: Stage95Config) -> tuple[int, ...]:
    cfg = s88.Stage88Config(config.history_path, config.predict_path, config.output_dir, config.eval_periods, max(WINDOWS))
    return s88.last_eval_positions(data, cfg)


def rules() -> tuple[Rule, ...]:
    return (
        Rule("wbag_shrink_wq20_t010", "shrink", "wq20", 0.10),
        Rule("wbag_shrink_wq25_t010", "shrink", "wq25", 0.10),
        Rule("wbag_shrink_wq33_t010", "shrink", "wq33", 0.10),
        Rule("wbag_shrink_wmean_t010", "shrink", "wmean", 0.10),
        Rule("wbag_no_top_wq25_t020", "no_top", "wq25", 0.20),
        Rule("wbag_no_top_wmean_t020", "no_top", "wmean", 0.20),
    )


def run_rule(rule_run: RuleRun, rule: Rule) -> dict[str, Any]:
    selected = [(pos, choose_action(rule_run.cache, pos, rule)) for pos in rule_run.eval_positions]
    return s88.selection_summary(rule_run.data, selected, rule.name)


def choose_action(cache: s94.StatCache, pos: int, rule: Rule) -> str:
    scores = window_scores(cache, pos, rule.metric)
    aggregated = aggregate(scores, rule.aggregator)
    best_idx = int(np.argmax(aggregated))
    if float(aggregated[best_idx]) <= rule.threshold:
        return "NO_BUY"
    return cache.actions[best_idx]


def window_scores(cache: s94.StatCache, pos: int, metric: str) -> np.ndarray:
    values = []
    for window in WINDOWS:
        stake = s94.window_sum(cache.stake, pos, window)
        no_top = s94.window_sum(cache.no_top, pos, window)
        net = s94.window_sum(cache.net, pos, window)
        positive_rate = s94.window_sum(cache.positive, pos, window) / float(window)
        no_top_roi = s94.divide_roi(no_top, stake)
        raw_roi = s94.divide_roi(net, stake)
        values.append(metric_score(metric, ScoreInputs(no_top_roi, raw_roi, positive_rate)))
    return np.stack(values, axis=1)


def metric_score(metric: str, inputs: ScoreInputs) -> np.ndarray:
    if metric == "no_top":
        return inputs.no_top_roi
    if metric == "shrink":
        return inputs.no_top_roi * np.sqrt(np.maximum(inputs.positive_rate, EPSILON))
    if metric == "raw_guard":
        return inputs.raw_roi + 0.35 * inputs.no_top_roi
    raise ValueError(f"unknown metric: {metric}")


def aggregate(scores: np.ndarray, aggregator: str) -> np.ndarray:
    weights = np.asarray(WINDOW_WEIGHTS, dtype=np.float64)
    if aggregator == "wmean":
        return scores @ weights
    if aggregator == "wq20":
        return weighted_quantile_rows(scores, QUANTILE_20, weights)
    if aggregator == "wq25":
        return weighted_quantile_rows(scores, QUANTILE_25, weights)
    if aggregator == "wq33":
        return weighted_quantile_rows(scores, QUANTILE_33, weights)
    raise ValueError(f"unknown aggregator: {aggregator}")


def weighted_quantile_rows(values: np.ndarray, quantile: float, weights: np.ndarray) -> np.ndarray:
    order = np.argsort(values, axis=1)
    sorted_values = np.take_along_axis(values, order, axis=1)
    sorted_weights = np.take_along_axis(np.broadcast_to(weights, values.shape), order, axis=1)
    cumulative = np.cumsum(sorted_weights, axis=1)
    target = quantile * float(weights.sum())
    index = (cumulative >= target).argmax(axis=1)
    return sorted_values[np.arange(values.shape[0]), index]


def comparison_rows(data: s88.EvalData, eval_positions: Sequence[int]) -> dict[str, Any]:
    rows = {"NO_BUY": s88.fixed_action_summary(data, eval_positions, "NO_BUY")}
    rows["stage90_rolling_w96_no_large_top_roi"] = s94.stage90_w96(data, eval_positions)
    rows["stage94_bag_shrink_q25_t010"] = stage94_best(data, eval_positions)
    return rows


def stage94_best(data: s88.EvalData, eval_positions: Sequence[int]) -> dict[str, Any]:
    cache = s94.build_cache(data)
    rule = s94.rules()[0]
    return s94.run_rule(s94.RuleRun(data, cache, eval_positions), rule)


def payload_for(report: ReportInput) -> dict[str, Any]:
    return {
        "stage": "stage95_weighted_window_bagging",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "recent-weighted lower-quantile window evidence controls non-exchangeable drift",
        "config": config_payload(report.config, report.data),
        "data_scope": s88.data_scope(report.data.draws, report.data.period_indices, report.eval_positions),
        "selectors": report.selectors,
        "comparisons": report.comparisons,
        "random_null": s88.random_null_panel(report.data, report.eval_positions, report.selectors),
        "forward_shadow": forward_shadow(report.config, report.data, s94.build_cache(report.data)),
        "verdict": verdict(report.selectors, report.comparisons),
    }


def config_payload(config: Stage95Config, data: s88.EvalData) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "ranking_sources": list(s90.RANKING_SOURCES),
        "plays": list(s90.PLAYS),
        "action_count": len(data.actions),
        "windows": list(WINDOWS),
        "window_weights": list(WINDOW_WEIGHTS),
        "rules": [rule.__dict__ for rule in rules()],
    }


def forward_shadow(config: Stage95Config, data: s88.EvalData, cache: s94.StatCache) -> dict[str, Any]:
    rankings = s88.ranking_sources(data.matrix, data.cumulative, len(data.draws))
    rows = {
        rule.name: s88.forward_action_payload(data, rankings, choose_action(cache, len(data.period_indices), rule))
        for rule in rules()
    }
    return {"target": s88.load_target(config.predict_path), "selectors": rows}


def verdict(selectors: Mapping[str, Mapping[str, Any]], comparisons: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best = max(selectors.values(), key=lambda row: (float(row["no_large_top_roi"]), float(row["roi"])))
    stage94 = comparisons["stage94_bag_shrink_q25_t010"]
    return {
        "production_allowed": False,
        "best_selector": best["name"],
        "best_roi": best["roi"],
        "best_net": best["total_net"],
        "best_no_large_top_roi": best["no_large_top_roi"],
        "beats_stage94": bool(float(best["total_net"]) > float(stage94["total_net"])),
        "recommendation": "shadow_only; weighted augmentation must beat unweighted bagging out of sample",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage95_weighted_window_bagging_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage95_weighted_window_bagging_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage95Config:
    return Stage95Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
