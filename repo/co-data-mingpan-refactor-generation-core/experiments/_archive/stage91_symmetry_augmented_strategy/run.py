"""Stage91 - symmetry-augmented deep strategy policy."""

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
from experiments.stage90_deep_bigplay_strategy import modeling
from experiments.stage90_deep_bigplay_strategy import run as s90
from experiments.stage91_symmetry_augmented_strategy.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v125_stage91_symmetry_augmented_strategy_20260601"
ODD_RATIO_INDEX = 7
FORCED_THRESHOLD = float("-inf")
MODEL_CONFIG = modeling.ModelConfig(hidden=48, epochs=8, batch_size=8192, lr=0.0025, weight_decay=1e-4, seed=9100)


@dataclass(frozen=True)
class Stage91Config:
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
    features: s90.FeatureBundle
    action_count: int
    config: Stage91Config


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


def run(config: Stage91Config) -> dict[str, Any]:
    data, strategies = s90.build_data(config)
    eval_positions = s88.last_eval_positions(data, s90.stage88_config(config))
    features = s90.build_features(data, config)
    state = ExperimentState(data, features, len(data.actions), config)
    selectors = run_augmented_panel(state, eval_positions)
    payload = payload_for(ReportInput(state, strategies, eval_positions, selectors))
    write_outputs(payload, config.output_dir)
    return payload


def run_augmented_panel(state: ExperimentState, eval_positions: Sequence[int]) -> dict[str, Any]:
    selected = {name: [] for name in selector_modes()}
    refit: RefitState | None = None
    for offset, pos in enumerate(eval_positions):
        if refit is None or offset % state.config.refit_every == 0:
            refit = refit_state(state, pos)
        predictions = modeling.predict(refit.bundle, s90.feature_slice(state.features, pos, state.action_count))
        for selector, mode in selector_modes().items():
            action = s90.choose_action(state.data, predictions, (mode, refit.thresholds[selector]))
            selected[selector].append((pos, action))
    return {name: s88.selection_summary(state.data, rows, name) for name, rows in selected.items()}


def selector_modes() -> dict[str, str]:
    return {
        "aug_forced_stable": "stable",
        "aug_calibrated_stable": "stable",
        "aug_forced_raw": "raw",
        "aug_calibrated_raw": "raw",
        "aug_calibrated_hybrid": "hybrid",
    }


def refit_state(state: ExperimentState, pos: int) -> RefitState:
    fit_start, fit_stop, cal_positions = s90.train_slices(pos, state.config)
    bundle = fit_augmented_range(state, fit_start, fit_stop)
    thresholds = calibrated_thresholds(state, bundle, cal_positions)
    thresholds["aug_forced_stable"] = FORCED_THRESHOLD
    thresholds["aug_forced_raw"] = FORCED_THRESHOLD
    return RefitState(bundle, thresholds)


def fit_augmented_range(state: ExperimentState, start: int, stop: int) -> modeling.ModelBundle:
    rows = slice(start * state.action_count, stop * state.action_count)
    train = modeling.TrainingData(
        state.features.x[rows],
        state.features.raw_y[rows],
        state.features.stable_y[rows],
        state.features.positive_y[rows],
        state.features.large_tail_y[rows],
    )
    return modeling.fit_model(augment_training_data(train), state.config.model)


def augment_training_data(train: modeling.TrainingData) -> modeling.TrainingData:
    flipped_x = train.x.copy()
    flipped_x[:, ODD_RATIO_INDEX] = 1.0 - flipped_x[:, ODD_RATIO_INDEX]
    return modeling.TrainingData(
        np.vstack([train.x, flipped_x]),
        np.concatenate([train.raw_y, train.raw_y]),
        np.concatenate([train.stable_y, train.stable_y]),
        np.concatenate([train.positive_y, train.positive_y]),
        np.concatenate([train.large_tail_y, train.large_tail_y]),
    )


def calibrated_thresholds(
    state: ExperimentState,
    bundle: modeling.ModelBundle,
    positions: Sequence[int],
) -> dict[str, float]:
    s90_state = s90.ExperimentState(state.data, state.features, state.action_count, state.config)
    return {
        "aug_calibrated_stable": s90.calibrate_threshold(s90_state, bundle, s90.CalibrationRequest(positions, "stable")),
        "aug_calibrated_raw": s90.calibrate_threshold(s90_state, bundle, s90.CalibrationRequest(positions, "raw")),
        "aug_calibrated_hybrid": s90.calibrate_threshold(s90_state, bundle, s90.CalibrationRequest(positions, "hybrid")),
    }


def payload_for(report: ReportInput) -> dict[str, Any]:
    state = report.state
    comparisons = comparison_rows(state.data, state.config)
    return {
        "stage": "stage91_symmetry_augmented_strategy",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "cyclic label symmetry augmentation reduces odd/even overfit without synthetic draws",
        "config": config_payload(state, report.strategies),
        "data_scope": s88.data_scope(state.data.draws, state.data.period_indices, report.eval_positions),
        "selectors": report.selectors,
        "comparisons": comparisons,
        "random_null": s88.random_null_panel(state.data, report.eval_positions, report.selectors),
        "forward_shadow": forward_shadow(state),
        "verdict": verdict(report.selectors, comparisons),
    }


def comparison_rows(data: s88.EvalData, config: Stage91Config) -> dict[str, Any]:
    rows = {"NO_BUY": s88.fixed_action_summary(data, eval_positions(data, config), "NO_BUY")}
    rows.update(s90.rolling_policy_panel(data, config))
    return {key: rows[key] for key in ("NO_BUY", "rolling_w96_no_large_top_roi") if key in rows}


def eval_positions(data: s88.EvalData, config: Stage91Config) -> tuple[int, ...]:
    return s88.last_eval_positions(data, s90.stage88_config(config))


def config_payload(state: ExperimentState, strategies: Sequence[s88.StrategySpec]) -> dict[str, Any]:
    return {
        "history_path": str(state.config.history_path),
        "predict_path": str(state.config.predict_path),
        "output_dir": str(state.config.output_dir),
        "plays": list(s90.PLAYS),
        "ranking_sources": list(s90.RANKING_SOURCES),
        "strategy_count": len(strategies),
        "action_count": len(state.data.actions),
        "feature_dim": int(state.features.x.shape[1]),
        "augmentation": "identity + cyclic_shift_1 parity flip on odd_ratio",
        "augmentation_factor": 2,
        "train_window": state.config.train_window,
        "calibration_window": state.config.calibration_window,
        "refit_every": state.config.refit_every,
        "model": dict(modeling.config_payload(state.config.model)),
    }


def forward_shadow(state: ExperimentState) -> dict[str, Any]:
    fit_start, fit_stop, cal_positions = s90.train_slices(len(state.data.period_indices), state.config)
    bundle = fit_augmented_range(state, fit_start, fit_stop)
    thresholds = calibrated_thresholds(state, bundle, cal_positions)
    thresholds["aug_forced_stable"] = FORCED_THRESHOLD
    thresholds["aug_forced_raw"] = FORCED_THRESHOLD
    with s90.stage88_overrides():
        x_forward = s90.stage89.forward_features(state.data, state.config.train_window)
    predictions = modeling.predict(bundle, x_forward)
    rankings = s88.ranking_sources(state.data.matrix, state.data.cumulative, len(state.data.draws))
    rows = {
        name: s88.forward_action_payload(state.data, rankings, s90.choose_action(state.data, predictions, (mode, thresholds[name])))
        for name, mode in selector_modes().items()
    }
    rows["rolling_w96_no_large_top_roi"] = rolling_forward_w96(state.data, rankings)
    return {"target": s88.load_target(state.config.predict_path), "selectors": rows}


def rolling_forward_w96(data: s88.EvalData, rankings: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    action_names = [action.name for action in data.actions]
    action = s88.choose_action(data, action_names, range(len(data.period_indices) - s90.TRAIN_WINDOW, len(data.period_indices)), "rolling_no_large_top_roi")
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
        "recommendation": "shadow_only; augmentation is valid only if it improves true-history evaluation",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage91_symmetry_augmented_strategy_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage91_symmetry_augmented_strategy_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage91Config:
    return Stage91Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
