"""Stage93 - multi-window feature-view augmented deep strategy policy."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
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
from experiments.stage90_deep_bigplay_strategy import modeling
from experiments.stage90_deep_bigplay_strategy import run as s90
from experiments.stage93_multiwindow_augmented_strategy.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v127_stage93_multiwindow_augmented_strategy_20260601"
LOOKBACK_VIEWS = (40, 60, 96, 120)
FORCED_THRESHOLD = float("-inf")
POSITIVE_INFINITY = float("inf")
MODEL_CONFIG = modeling.ModelConfig(hidden=48, epochs=5, batch_size=8192, lr=0.0025, weight_decay=1e-4, seed=9300)


@dataclass(frozen=True)
class Stage93Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = s90.TRAIN_WINDOW
    calibration_window: int = s90.CALIBRATION_WINDOW
    refit_every: int = s90.REFIT_EVERY
    model: modeling.ModelConfig = MODEL_CONFIG


@dataclass(frozen=True)
class ExperimentState:
    data: s88.EvalData
    features: Mapping[int, s90.FeatureBundle]
    action_count: int
    config: Stage93Config


@dataclass(frozen=True)
class RefitState:
    bundle: modeling.ModelBundle
    thresholds: Mapping[str, float]


@dataclass(frozen=True)
class ReportInput:
    state: ExperimentState
    strategies: Sequence[s88.StrategySpec]
    eval_positions: Sequence[int]
    selectors: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class CalibrationRequest:
    positions: Sequence[int]
    mode: str


def run(config: Stage93Config) -> dict[str, Any]:
    data, strategies = s90.build_data(config)
    eval_positions = evaluation_positions(data, config)
    features = build_feature_views(data, config)
    state = ExperimentState(data, features, len(data.actions), config)
    selectors = run_augmented_panel(state, eval_positions)
    payload = payload_for(ReportInput(state, strategies, eval_positions, selectors))
    write_outputs(payload, config.output_dir)
    return payload


def evaluation_positions(data: s88.EvalData, config: Stage93Config) -> tuple[int, ...]:
    cfg = s88.Stage88Config(config.history_path, config.predict_path, config.output_dir, config.eval_periods, max(LOOKBACK_VIEWS))
    return s88.last_eval_positions(data, cfg)


def build_feature_views(data: s88.EvalData, config: Stage93Config) -> dict[int, s90.FeatureBundle]:
    return {lookback: s90.build_features(data, replace(config, train_window=lookback)) for lookback in LOOKBACK_VIEWS}


def run_augmented_panel(state: ExperimentState, eval_positions: Sequence[int]) -> dict[str, Any]:
    selected = {name: [] for name in selector_modes()}
    refit: RefitState | None = None
    for offset, pos in enumerate(eval_positions):
        if refit is None or offset % state.config.refit_every == 0:
            refit = refit_state(state, pos)
        predictions = predict_views(refit.bundle, state, pos)
        for selector, mode in selector_modes().items():
            action = s90.choose_action(state.data, predictions, (mode, refit.thresholds[selector]))
            selected[selector].append((pos, action))
    return {name: s88.selection_summary(state.data, rows, name) for name, rows in selected.items()}


def selector_modes() -> dict[str, str]:
    return {
        "mw_forced_stable": "stable",
        "mw_calibrated_stable": "stable",
        "mw_forced_raw": "raw",
        "mw_calibrated_raw": "raw",
        "mw_calibrated_hybrid": "hybrid",
    }


def refit_state(state: ExperimentState, pos: int) -> RefitState:
    fit_start, fit_stop, cal_positions = s90.train_slices(pos, state.config)
    bundle = fit_multiwindow_range(state, fit_start, fit_stop)
    thresholds = calibrated_thresholds(state, bundle, cal_positions)
    thresholds["mw_forced_stable"] = FORCED_THRESHOLD
    thresholds["mw_forced_raw"] = FORCED_THRESHOLD
    return RefitState(bundle, thresholds)


def fit_multiwindow_range(state: ExperimentState, start: int, stop: int) -> modeling.ModelBundle:
    rows = slice(start * state.action_count, stop * state.action_count)
    reference = next(iter(state.features.values()))
    train = modeling.TrainingData(
        np.vstack([view.x[rows] for view in state.features.values()]),
        repeat_targets(reference.raw_y[rows]),
        repeat_targets(reference.stable_y[rows]),
        repeat_targets(reference.positive_y[rows]),
        repeat_targets(reference.large_tail_y[rows]),
    )
    return modeling.fit_model(train, state.config.model)


def repeat_targets(values: np.ndarray) -> np.ndarray:
    return np.concatenate([values for _ in LOOKBACK_VIEWS])


def predict_views(bundle: modeling.ModelBundle, state: ExperimentState, pos: int) -> dict[str, np.ndarray]:
    predictions = [
        modeling.predict(bundle, s90.feature_slice(view, pos, state.action_count))
        for view in state.features.values()
    ]
    return {key: np.mean([row[key] for row in predictions], axis=0) for key in predictions[0]}


def calibrated_thresholds(
    state: ExperimentState,
    bundle: modeling.ModelBundle,
    positions: Sequence[int],
) -> dict[str, float]:
    return {
        "mw_calibrated_stable": calibrate_threshold(state, bundle, CalibrationRequest(positions, "stable")),
        "mw_calibrated_raw": calibrate_threshold(state, bundle, CalibrationRequest(positions, "raw")),
        "mw_calibrated_hybrid": calibrate_threshold(state, bundle, CalibrationRequest(positions, "hybrid")),
    }


def calibrate_threshold(state: ExperimentState, bundle: modeling.ModelBundle, request: CalibrationRequest) -> float:
    if not request.positions:
        return POSITIVE_INFINITY
    scores = best_scores(state, bundle, request)
    candidates = s90.threshold_candidates(scores)
    context = s90.CalibrationContext(state.data, scores, request.mode)
    return max(candidates, key=lambda threshold: s90.calibration_key(context, threshold))


def best_scores(state: ExperimentState, bundle: modeling.ModelBundle, request: CalibrationRequest) -> list[tuple[int, int, float]]:
    rows = []
    for pos in request.positions:
        scores = s90.score_values(predict_views(bundle, state, pos), request.mode)
        best_idx = int(np.argmax(scores))
        rows.append((pos, best_idx, float(scores[best_idx])))
    return rows


def payload_for(report: ReportInput) -> dict[str, Any]:
    state = report.state
    comparisons = comparison_rows(state.data, state.config)
    return {
        "stage": "stage93_multiwindow_augmented_strategy",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "multi-window feature views augment each true action-period label",
        "config": config_payload(state, report.strategies),
        "data_scope": s88.data_scope(state.data.draws, state.data.period_indices, report.eval_positions),
        "selectors": report.selectors,
        "comparisons": comparisons,
        "random_null": s88.random_null_panel(state.data, report.eval_positions, report.selectors),
        "forward_shadow": forward_shadow(state),
        "verdict": verdict(report.selectors, comparisons),
    }


def comparison_rows(data: s88.EvalData, config: Stage93Config) -> dict[str, Any]:
    rows = {"NO_BUY": s88.fixed_action_summary(data, evaluation_positions(data, config), "NO_BUY")}
    rows.update(s90.rolling_policy_panel(data, config))
    return {key: rows[key] for key in ("NO_BUY", "rolling_w96_no_large_top_roi") if key in rows}


def config_payload(state: ExperimentState, strategies: Sequence[s88.StrategySpec]) -> dict[str, Any]:
    return {
        "history_path": str(state.config.history_path),
        "predict_path": str(state.config.predict_path),
        "output_dir": str(state.config.output_dir),
        "plays": list(s90.PLAYS),
        "ranking_sources": list(s90.RANKING_SOURCES),
        "strategy_count": len(strategies),
        "action_count": len(state.data.actions),
        "feature_dim": int(next(iter(state.features.values())).x.shape[1]),
        "lookback_views": list(LOOKBACK_VIEWS),
        "train_window": state.config.train_window,
        "calibration_window": state.config.calibration_window,
        "refit_every": state.config.refit_every,
        "model": dict(modeling.config_payload(state.config.model)),
    }


def forward_shadow(state: ExperimentState) -> dict[str, Any]:
    fit_start, fit_stop, cal_positions = s90.train_slices(len(state.data.period_indices), state.config)
    bundle = fit_multiwindow_range(state, fit_start, fit_stop)
    thresholds = calibrated_thresholds(state, bundle, cal_positions)
    thresholds["mw_forced_stable"] = FORCED_THRESHOLD
    thresholds["mw_forced_raw"] = FORCED_THRESHOLD
    predictions = forward_predictions(bundle, state)
    rankings = s88.ranking_sources(state.data.matrix, state.data.cumulative, len(state.data.draws))
    rows = {
        name: s88.forward_action_payload(state.data, rankings, s90.choose_action(state.data, predictions, (mode, thresholds[name])))
        for name, mode in selector_modes().items()
    }
    rows["rolling_w96_no_large_top_roi"] = rolling_forward_w96(state.data, rankings)
    return {"target": s88.load_target(state.config.predict_path), "selectors": rows}


def forward_predictions(bundle: modeling.ModelBundle, state: ExperimentState) -> dict[str, np.ndarray]:
    with s90.stage88_overrides():
        rows = [
            modeling.predict(bundle, s90.stage89.forward_features(state.data, lookback))
            for lookback in LOOKBACK_VIEWS
        ]
    return {key: np.mean([row[key] for row in rows], axis=0) for key in rows[0]}


def rolling_forward_w96(data: s88.EvalData, rankings: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    action_names = [action.name for action in data.actions]
    window = range(len(data.period_indices) - s90.TRAIN_WINDOW, len(data.period_indices))
    action = s88.choose_action(data, action_names, window, "rolling_no_large_top_roi")
    return s88.forward_action_payload(data, rankings, action)


def verdict(selectors: Mapping[str, Mapping[str, Any]], comparisons: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best = max(selectors.values(), key=lambda row: (float(row["roi"]), float(row["no_large_top_roi"])))
    rolling = comparisons["rolling_w96_no_large_top_roi"]
    return {
        "production_allowed": False,
        "best_augmented_selector": best["name"],
        "best_augmented_roi": best["roi"],
        "best_augmented_net": best["total_net"],
        "beats_stage90_rolling_w96": bool(float(best["total_net"]) > float(rolling["total_net"])),
        "recommendation": "shadow_only; multi-window augmentation must beat the rolling policy on true history",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage93_multiwindow_augmented_strategy_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage93_multiwindow_augmented_strategy_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage93Config:
    return Stage93Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
