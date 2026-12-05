"""Stage90 - deep strategy policy with explicit big-play split."""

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

from experiments.stage88_full80_strategy_policy import run as s88
from experiments.stage89_deep_strategy_split import run as stage89
from experiments.stage90_deep_bigplay_strategy import modeling
from experiments.stage90_deep_bigplay_strategy.reporting import markdown

TRAIN_WINDOW = 96
CALIBRATION_WINDOW = 24
REFIT_EVERY = 20
MAX_TICKETS = 20
DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v124_stage90_deep_bigplay_strategy_20260601"
ROLLING_WINDOWS = (40, 60, 96, 120)
ROLLING_SELECTORS = ("rolling_raw_roi", "rolling_no_large_top_roi", "rolling_robust_utility")
PLAYS = ("xuan3", "xuan4", "xuan7", "xuan8")
RANKING_SOURCES = (
    "prev_draw",
    "cold_w20",
    "cold_w30",
    "cold_w60",
    "cold_w240",
    "hot_w20",
    "hot_w60",
    "gap_omission",
    "blend_cold_gap",
)
THRESHOLD_QUANTILES = (0.0, 0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.95)
NEGATIVE_INFINITY = float("-inf")
POSITIVE_INFINITY = float("inf")
STABLE_POSITIVE_WEIGHT = 0.20
STABLE_TAIL_PENALTY = 0.45
RAW_POSITIVE_WEIGHT = 0.15
RAW_TAIL_WEIGHT = 0.30
HYBRID_STABLE_WEIGHT = 0.65
HYBRID_RAW_WEIGHT = 0.35
HYBRID_POSITIVE_WEIGHT = 0.20
HYBRID_TAIL_PENALTY = 0.10
MIN_FIT_PERIODS = 40


@dataclass(frozen=True)
class Stage90Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = TRAIN_WINDOW
    calibration_window: int = CALIBRATION_WINDOW
    refit_every: int = REFIT_EVERY
    model: modeling.ModelConfig = modeling.ModelConfig()


@dataclass(frozen=True)
class FeatureBundle:
    x: np.ndarray
    raw_y: np.ndarray
    stable_y: np.ndarray
    positive_y: np.ndarray
    large_tail_y: np.ndarray
    names: tuple[str, ...]


@dataclass(frozen=True)
class RefitState:
    bundle: modeling.ModelBundle
    thresholds: Mapping[str, float]


@dataclass(frozen=True)
class ExperimentState:
    data: s88.EvalData
    features: FeatureBundle
    action_count: int
    config: Stage90Config


@dataclass(frozen=True)
class CalibrationRequest:
    positions: Sequence[int]
    mode: str


@dataclass(frozen=True)
class CalibrationContext:
    data: s88.EvalData
    rows: Sequence[tuple[int, int, float]]
    mode: str


@dataclass(frozen=True)
class ReportContext:
    config: Stage90Config
    data: s88.EvalData
    strategies: Sequence[s88.StrategySpec]
    features: FeatureBundle
    eval_positions: Sequence[int]
    selectors: Mapping[str, Mapping[str, Any]]
    baselines: Mapping[str, Mapping[str, Any]]


def run(config: Stage90Config) -> dict[str, Any]:
    data, strategies = build_data(config)
    eval_positions = s88.last_eval_positions(data, stage88_config(config))
    features = build_features(data, config)
    state = ExperimentState(data, features, len(data.actions), config)
    selectors = {**run_policy_panel(state, eval_positions), **rolling_policy_panel(data, config)}
    baselines = fixed_baselines(data, eval_positions)
    payload = payload_for(ReportContext(config, data, strategies, features, eval_positions, selectors, baselines))
    write_outputs(payload, config.output_dir)
    return payload


def build_data(config: Stage90Config) -> tuple[s88.EvalData, tuple[s88.StrategySpec, ...]]:
    with stage88_overrides():
        draws = tuple(s88.load_history(config.history_path))
        matrix = s88.draw_matrix(draws)
        cumulative = s88.cumulative_matrix(matrix)
        start = max(max(s88.WINDOWS), len(draws) - config.eval_periods - history_lookback(config))
        period_indices = tuple(range(start, len(draws)))
        strategies = tuple(s88.generate_strategy_specs())
        actions = tuple(s88.ActionSpec(f"{source}::{spec.name}", source, spec) for source in RANKING_SOURCES for spec in strategies)
        series = s88.evaluate_all(draws, matrix, cumulative, period_indices, actions)
    return s88.EvalData(draws, matrix, cumulative, period_indices, actions, series), strategies


@contextmanager
def stage88_overrides() -> Iterator[None]:
    old_plays = s88.PLAYS
    old_sources = s88.RANKING_SOURCES
    old_max_tickets = s88.MAX_TICKETS_PER_PERIOD
    try:
        s88.PLAYS = PLAYS
        s88.RANKING_SOURCES = RANKING_SOURCES
        s88.MAX_TICKETS_PER_PERIOD = MAX_TICKETS
        yield
    finally:
        s88.PLAYS = old_plays
        s88.RANKING_SOURCES = old_sources
        s88.MAX_TICKETS_PER_PERIOD = old_max_tickets


def stage88_config(config: Stage90Config) -> s88.Stage88Config:
    return s88.Stage88Config(config.history_path, config.predict_path, config.output_dir, config.eval_periods, config.train_window)


def history_lookback(config: Stage90Config) -> int:
    return max(config.train_window, max(ROLLING_WINDOWS))


def build_features(data: s88.EvalData, config: Stage90Config) -> FeatureBundle:
    with stage88_overrides():
        base = stage89.build_features(data, config.train_window)
    return FeatureBundle(
        x=base.x,
        raw_y=raw_targets(data),
        stable_y=base.stable_y,
        positive_y=base.positive_y,
        large_tail_y=base.large_tail_y,
        names=base.names,
    )


def raw_targets(data: s88.EvalData) -> np.ndarray:
    rows = []
    for pos in range(len(data.period_indices)):
        for action in data.actions:
            stake = max(float(data.series[action.name]["stake"][pos]), 1.0)
            rows.append(float(data.series[action.name]["net"][pos]) / stake)
    return np.asarray(rows, dtype=np.float32)


def run_policy_panel(experiment: ExperimentState, eval_positions: Sequence[int]) -> dict[str, Any]:
    selected = {name: [] for name in selector_modes()}
    refit: RefitState | None = None
    for offset, pos in enumerate(eval_positions):
        if refit is None or offset % experiment.config.refit_every == 0:
            refit = refit_state(experiment, pos)
        predictions = modeling.predict(refit.bundle, feature_slice(experiment.features, pos, experiment.action_count))
        for selector, mode in selector_modes().items():
            action = choose_action(experiment.data, predictions, (mode, refit.thresholds[selector]))
            selected[selector].append((pos, action))
    return {name: s88.selection_summary(experiment.data, rows, name) for name, rows in selected.items()}


def selector_modes() -> dict[str, str]:
    return {
        "deep_forced_stable": "stable",
        "deep_calibrated_stable": "stable",
        "deep_forced_raw": "raw",
        "deep_calibrated_raw": "raw",
        "deep_calibrated_hybrid": "hybrid",
    }


def rolling_policy_panel(data: s88.EvalData, config: Stage90Config) -> dict[str, Any]:
    rows = {}
    for lookback in ROLLING_WINDOWS:
        eval_positions = rolling_eval_positions(data, config, lookback)
        for selector in ROLLING_SELECTORS:
            name = f"rolling_w{lookback}_{selector.removeprefix('rolling_')}"
            row = s88.run_selector(data, eval_positions, selector, lookback)
            rows[name] = {**row, "name": name}
    return rows


def rolling_eval_positions(data: s88.EvalData, config: Stage90Config, lookback: int) -> tuple[int, ...]:
    cfg = s88.Stage88Config(config.history_path, config.predict_path, config.output_dir, config.eval_periods, lookback)
    return s88.last_eval_positions(data, cfg)


def refit_state(state: ExperimentState, pos: int) -> RefitState:
    fit_start, fit_stop, cal_positions = train_slices(pos, state.config)
    bundle = fit_range(state, fit_start, fit_stop)
    thresholds = calibrate_thresholds(state, bundle, cal_positions)
    thresholds["deep_forced_stable"] = NEGATIVE_INFINITY
    thresholds["deep_forced_raw"] = NEGATIVE_INFINITY
    return RefitState(bundle, thresholds)


def train_slices(pos: int, config: Stage90Config) -> tuple[int, int, tuple[int, ...]]:
    fit_start = max(0, pos - config.train_window)
    cal_start = max(fit_start + MIN_FIT_PERIODS, pos - config.calibration_window)
    fit_stop = min(cal_start, pos)
    if fit_stop <= fit_start:
        raise ValueError(f"empty fit slice: start={fit_start}, stop={fit_stop}, pos={pos}")
    return fit_start, fit_stop, tuple(range(fit_stop, pos))


def fit_range(state: ExperimentState, start: int, stop: int) -> modeling.ModelBundle:
    rows = slice(start * state.action_count, stop * state.action_count)
    return modeling.fit_model(
        modeling.TrainingData(
            state.features.x[rows],
            state.features.raw_y[rows],
            state.features.stable_y[rows],
            state.features.positive_y[rows],
            state.features.large_tail_y[rows],
        ),
        state.config.model,
    )


def calibrate_thresholds(state: ExperimentState, bundle: modeling.ModelBundle, positions: Sequence[int]) -> dict[str, float]:
    return {
        "deep_calibrated_stable": calibrate_threshold(state, bundle, CalibrationRequest(positions, "stable")),
        "deep_calibrated_raw": calibrate_threshold(state, bundle, CalibrationRequest(positions, "raw")),
        "deep_calibrated_hybrid": calibrate_threshold(state, bundle, CalibrationRequest(positions, "hybrid")),
    }


def calibrate_threshold(state: ExperimentState, bundle: modeling.ModelBundle, request: CalibrationRequest) -> float:
    if not request.positions:
        return POSITIVE_INFINITY
    scores = best_scores(state, bundle, request)
    candidates = threshold_candidates(scores)
    context = CalibrationContext(state.data, scores, request.mode)
    return max(candidates, key=lambda threshold: calibration_key(context, threshold))


def best_scores(state: ExperimentState, bundle: modeling.ModelBundle, request: CalibrationRequest) -> list[tuple[int, int, float]]:
    rows = []
    for pos in request.positions:
        predictions = modeling.predict(bundle, feature_slice(state.features, pos, state.action_count))
        scores = score_values(predictions, request.mode)
        best_idx = int(np.argmax(scores))
        rows.append((pos, best_idx, float(scores[best_idx])))
    return rows


def threshold_candidates(scores: Sequence[tuple[int, int, float]]) -> tuple[float, ...]:
    values = np.asarray([row[2] for row in scores], dtype=np.float64)
    quantiles = tuple(float(np.quantile(values, q)) for q in THRESHOLD_QUANTILES)
    return tuple(sorted({NEGATIVE_INFINITY, 0.0, *quantiles, float(values.max()), POSITIVE_INFINITY}))


def calibration_key(context: CalibrationContext, threshold: float) -> tuple[float, float, int]:
    selected = [(row[0], action_for_score(context.data, row, threshold)) for row in context.rows]
    summary = s88.summarize_rows(s88.materialize_selection(context.data, selected))
    utility = float(summary["total_net"] if context.mode == "raw" else summary["total_net_no_large_top"])
    roi = float(summary["roi"] if context.mode == "raw" else summary["no_large_top_roi"])
    return utility, roi, -int(summary["bet_periods"])


def action_for_score(data: s88.EvalData, score_row: tuple[int, int, float], threshold: float) -> str:
    _, index, score = score_row
    if score <= threshold:
        return "NO_BUY"
    return data.actions[index].name


def choose_action(data: s88.EvalData, predictions: Mapping[str, np.ndarray], rule: tuple[str, float]) -> str:
    mode, threshold = rule
    scores = score_values(predictions, mode)
    best_idx = int(np.argmax(scores))
    if float(scores[best_idx]) <= threshold:
        return "NO_BUY"
    return data.actions[best_idx].name


def score_values(predictions: Mapping[str, np.ndarray], mode: str) -> np.ndarray:
    if mode == "stable":
        return predictions["stable"] + STABLE_POSITIVE_WEIGHT * predictions["positive"] - STABLE_TAIL_PENALTY * predictions["large_tail"]
    if mode == "raw":
        return predictions["raw"] + RAW_POSITIVE_WEIGHT * predictions["positive"] + RAW_TAIL_WEIGHT * predictions["large_tail"]
    if mode == "hybrid":
        return (
            HYBRID_STABLE_WEIGHT * predictions["stable"]
            + HYBRID_RAW_WEIGHT * predictions["raw"]
            + HYBRID_POSITIVE_WEIGHT * predictions["positive"]
            - HYBRID_TAIL_PENALTY * predictions["large_tail"]
        )
    raise ValueError(f"unknown score mode: {mode}")


def feature_slice(features: FeatureBundle, pos: int, action_count: int) -> np.ndarray:
    return features.x[pos * action_count : (pos + 1) * action_count]


def fixed_baselines(data: s88.EvalData, positions: Sequence[int]) -> dict[str, Any]:
    names = ("NO_BUY", "prev_draw::xuan8_single_top8", "prev_draw::xuan7_single_top7", "gap_omission::xuan4_dantuo_d2_t6")
    return {name: s88.fixed_action_summary(data, positions, name) for name in names if name == "NO_BUY" or name in data.series}


def payload_for(context: ReportContext) -> dict[str, Any]:
    return {
        "stage": "stage90_deep_bigplay_strategy",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "big plays need raw and no-large-top heads plus train-window threshold calibration",
        "config": config_payload(context),
        "data_scope": s88.data_scope(context.data.draws, context.data.period_indices, context.eval_positions),
        "selectors": context.selectors,
        "baselines": context.baselines,
        "random_null": s88.random_null_panel(context.data, context.eval_positions, context.selectors),
        "hindsight_not_promotable": s88.hindsight_fixed_best(context.data, context.eval_positions),
        "forward_shadow": forward_shadow(context.data, context.features, context.config),
        "verdict": verdict(context.selectors, context.baselines),
    }


def config_payload(context: ReportContext) -> dict[str, Any]:
    return {
        "history_path": str(context.config.history_path),
        "predict_path": str(context.config.predict_path),
        "output_dir": str(context.config.output_dir),
        "ranking_sources": list(RANKING_SOURCES),
        "plays": list(PLAYS),
        "strategy_count": len(context.strategies),
        "action_count": len(context.data.actions),
        "feature_dim": int(context.features.x.shape[1]),
        "max_tickets_per_period": MAX_TICKETS,
        "rolling_windows": list(ROLLING_WINDOWS),
        "train_window": context.config.train_window,
        "calibration_window": context.config.calibration_window,
        "refit_every": context.config.refit_every,
        "model": dict(modeling.config_payload(context.config.model)),
    }


def forward_shadow(data: s88.EvalData, features: FeatureBundle, config: Stage90Config) -> dict[str, Any]:
    action_count = len(data.actions)
    fit_start, fit_stop, cal_positions = train_slices(len(data.period_indices), config)
    state = ExperimentState(data, features, action_count, config)
    bundle = fit_range(state, fit_start, fit_stop)
    thresholds = calibrate_thresholds(state, bundle, cal_positions)
    with stage88_overrides():
        x_forward = stage89.forward_features(data, config.train_window)
    predictions = modeling.predict(bundle, x_forward)
    rankings = s88.ranking_sources(data.matrix, data.cumulative, len(data.draws))
    rows = {
        name: s88.forward_action_payload(data, rankings, choose_action(data, predictions, (mode, thresholds.get(name, NEGATIVE_INFINITY))))
        for name, mode in selector_modes().items()
    }
    rows.update(rolling_forward(data, config, rankings))
    return {"target": s88.load_target(config.predict_path), "selectors": rows}


def rolling_forward(data: s88.EvalData, config: Stage90Config, rankings: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    rows = {}
    action_names = [action.name for action in data.actions]
    for lookback in ROLLING_WINDOWS:
        window = range(len(data.period_indices) - lookback, len(data.period_indices))
        for selector in ROLLING_SELECTORS:
            name = f"rolling_w{lookback}_{selector.removeprefix('rolling_')}"
            action = s88.choose_action(data, action_names, window, selector)
            rows[name] = s88.forward_action_payload(data, rankings, action)
    return rows


def verdict(selectors: Mapping[str, Mapping[str, Any]], baselines: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best_raw = max(selectors.values(), key=lambda row: (float(row["roi"]), float(row["total_net"])))
    best_stable = max(selectors.values(), key=lambda row: (float(row["no_large_top_roi"]), float(row["total_net_no_large_top"])))
    return {
        "production_allowed": False,
        "best_raw_selector": best_raw["name"],
        "best_raw_roi": best_raw["roi"],
        "best_raw_net": best_raw["total_net"],
        "best_stable_selector": best_stable["name"],
        "best_stable_no_large_top_roi": best_stable["no_large_top_roi"],
        "beats_no_buy_on_net": bool(float(best_raw["total_net"]) > float(baselines["NO_BUY"]["total_net"])),
        "recommendation": "shadow_only; positive raw ROI must survive no-large-top and forward archive checks",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage90_deep_bigplay_strategy_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage90_deep_bigplay_strategy_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage90Config:
    return Stage90Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
