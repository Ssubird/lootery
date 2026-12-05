"""Stage89 - deep strategy policy with large-prize split targets."""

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
from experiments.stage89_deep_strategy_split import modeling
from experiments.stage89_deep_strategy_split.reporting import markdown

TRAIN_WINDOW = 60
REFIT_EVERY = 40
DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v123_stage89_deep_strategy_split_20260601"


@dataclass(frozen=True)
class Stage89Config:
    history_path: Path = s88.DEFAULT_HISTORY
    predict_path: Path = s88.DEFAULT_PREDICT
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s88.EVAL_PERIODS
    train_window: int = TRAIN_WINDOW
    refit_every: int = REFIT_EVERY
    model: modeling.ModelConfig = modeling.ModelConfig()


@dataclass(frozen=True)
class FeatureBundle:
    x: np.ndarray
    stable_y: np.ndarray
    positive_y: np.ndarray
    large_tail_y: np.ndarray
    names: tuple[str, ...]


def run(config: Stage89Config) -> dict[str, Any]:
    data = build_stage88_data(config)
    eval_positions = s88.last_eval_positions(data, stage88_config(config))
    features = build_features(data, config.train_window)
    selectors = {
        "deep_abstain_stable": run_deep_selector(data, features, eval_positions, config, "abstain"),
        "deep_forced_stable": run_deep_selector(data, features, eval_positions, config, "forced"),
        "deep_tail_shadow": run_deep_selector(data, features, eval_positions, config, "tail_shadow"),
    }
    baselines = s88.fixed_baselines(data, eval_positions)
    payload = {
        "stage": "stage89_deep_strategy_split",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "large-prize outcomes should be split from stable strategy utility before deep policy learning",
        "config": config_payload(config, data, features),
        "data_scope": s88.data_scope(data.draws, data.period_indices, eval_positions),
        "selectors": selectors,
        "baselines": baselines,
        "random_null": s88.random_null_panel(data, eval_positions, selectors),
        "forward_shadow": forward_shadow(data, features, config),
        "verdict": verdict(selectors, baselines),
    }
    write_outputs(payload, config.output_dir)
    return payload


def build_stage88_data(config: Stage89Config) -> s88.EvalData:
    cfg = stage88_config(config)
    draws = tuple(s88.load_history(config.history_path))
    matrix = s88.draw_matrix(draws)
    cumulative = s88.cumulative_matrix(matrix)
    period_indices = tuple(range(max(max(s88.WINDOWS), len(draws) - cfg.eval_periods - cfg.policy_lookback), len(draws)))
    strategies = tuple(s88.generate_strategy_specs())
    actions = tuple(s88.ActionSpec(f"{source}::{spec.name}", source, spec) for source in s88.RANKING_SOURCES for spec in strategies)
    series = s88.evaluate_all(draws, matrix, cumulative, period_indices, actions)
    return s88.EvalData(draws, matrix, cumulative, period_indices, actions, series)


def stage88_config(config: Stage89Config) -> s88.Stage88Config:
    return s88.Stage88Config(config.history_path, config.predict_path, config.output_dir, config.eval_periods, config.train_window)


def build_features(data: s88.EvalData, lookback: int) -> FeatureBundle:
    names = feature_names()
    rows, stable, positive, large_tail = [], [], [], []
    for pos in range(len(data.period_indices)):
        source_scores = s88.source_scores(data.matrix, data.cumulative, data.period_indices[pos])
        source_rankings = {key: s88.rank_from_scores(value) for key, value in source_scores.items()}
        for action in data.actions:
            row = feature_row(data, pos, action, source_scores, source_rankings[action.source], lookback)
            rows.append(row)
            labels = target_row(data.series[action.name], pos)
            stable.append(labels["stable"])
            positive.append(labels["positive"])
            large_tail.append(labels["large_tail"])
    return FeatureBundle(
        x=np.asarray(rows, dtype=np.float32),
        stable_y=np.asarray(stable, dtype=np.float32),
        positive_y=np.asarray(positive, dtype=np.float32),
        large_tail_y=np.asarray(large_tail, dtype=np.float32),
        names=names,
    )


def feature_names() -> tuple[str, ...]:
    return tuple(
        ["ticket_count", "play_size", "pool_size", "dan", "tuo", "wheel_t", "unique_count", "odd_ratio", "prev_overlap"]
        + [f"source_{name}" for name in s88.RANKING_SOURCES]
        + [f"play_{name}" for name in s88.PLAYS]
        + [f"mode_{name}" for name in ("single", "fushi", "dantuo", "wheel")]
        + ["roll_roi", "roll_no_top_roi", "roll_positive", "roll_drawdown", "roll_best_share", "roll_avg_best_hits"]
        + ["source_score_mean"]
    )


def feature_row(
    data: s88.EvalData,
    pos: int,
    action: s88.ActionSpec,
    source_scores: Mapping[str, np.ndarray],
    ranking: Sequence[int],
    lookback: int,
) -> list[float]:
    width = strategy_width(action.strategy)
    unique = tuple(int(number) for number in ranking[:width])
    stats = rolling_action_stats(data.series[action.name], max(0, pos - lookback), pos)
    history_index = data.period_indices[pos] if pos < len(data.period_indices) else len(data.draws)
    values = structural_features(data, history_index, action, unique)
    values.extend(one_hot(action.source, s88.RANKING_SOURCES))
    values.extend(one_hot(action.strategy.play, s88.PLAYS))
    values.extend(one_hot(action.strategy.mode, ("single", "fushi", "dantuo", "wheel")))
    values.extend(stats)
    values.append(float(np.mean(source_scores[action.source][[n - 1 for n in unique]])) if unique else 0.0)
    return values


def strategy_width(strategy: s88.StrategySpec) -> int:
    if strategy.mode == "single":
        return int(strategy.params["k"])
    if strategy.mode == "fushi":
        return int(strategy.params["pool_size"])
    if strategy.mode == "dantuo":
        return int(strategy.params["dan"]) + int(strategy.params["tuo"])
    if strategy.mode == "wheel":
        return int(strategy.params["pool_size"])
    raise ValueError(f"unknown strategy mode: {strategy.mode}")


def structural_features(data: s88.EvalData, history_index: int, action: s88.ActionSpec, unique: Sequence[int]) -> list[float]:
    strategy = action.strategy
    previous = set(np.flatnonzero(data.matrix[history_index - 1] == 1) + 1)
    odd = sum(number % 2 for number in unique)
    return [
        strategy.ticket_count / float(s88.MAX_TICKETS_PER_PERIOD),
        s88.PLAY_SIZE[strategy.play] / 10.0,
        float(strategy.params.get("pool_size", 0)) / 13.0,
        float(strategy.params.get("dan", 0)) / 3.0,
        float(strategy.params.get("tuo", 0)) / 8.0,
        float(strategy.params.get("t", 0)) / 8.0,
        len(unique) / 20.0,
        odd / max(len(unique), 1),
        len(set(unique) & previous) / max(len(unique), 1),
    ]


def one_hot(value: str, choices: Sequence[str]) -> list[float]:
    return [1.0 if value == item else 0.0 for item in choices]


def rolling_action_stats(series: Mapping[str, Sequence[float]], start: int, stop: int) -> list[float]:
    if stop <= start:
        return [-1.0, -1.0, 0.0, 0.0, 1.0, 0.0]
    stats = s88.window_stats(series, range(start, stop))
    best_hits = np.asarray(series["best_hits"][start:stop], dtype=np.float64)
    return [
        float(stats["roi"]),
        float(stats["no_large_top_roi"]),
        float(stats["positive_rate"]),
        float(stats["drawdown_ratio"]),
        float(stats["best_win_share"]),
        float(best_hits.mean()) if best_hits.size else 0.0,
    ]


def target_row(series: Mapping[str, Sequence[float]], pos: int) -> dict[str, float]:
    stake = max(float(series["stake"][pos]), 1.0)
    net = float(series["net"][pos])
    stable_net = float(series["net_no_large_top"][pos])
    return {
        "stable": stable_net / stake,
        "positive": 1.0 if net > 0 else 0.0,
        "large_tail": 1.0 if (net - stable_net) > 0 else 0.0,
    }


def run_deep_selector(
    data: s88.EvalData,
    features: FeatureBundle,
    eval_positions: Sequence[int],
    config: Stage89Config,
    mode: str,
) -> dict[str, Any]:
    selected = []
    bundle: modeling.ModelBundle | None = None
    action_count = len(data.actions)
    for offset, pos in enumerate(eval_positions):
        if bundle is None or offset % config.refit_every == 0:
            bundle = fit_for_position(features, pos, action_count, config)
        predictions = modeling.predict(bundle, feature_slice(features, pos, action_count))
        action = choose_action(data, predictions, mode)
        selected.append((pos, action))
    return s88.selection_summary(data, selected, f"deep_{mode}")


def fit_for_position(features: FeatureBundle, pos: int, action_count: int, config: Stage89Config) -> modeling.ModelBundle:
    start = max(0, pos - config.train_window)
    row_slice = slice(start * action_count, pos * action_count)
    return modeling.fit_model(
        features.x[row_slice],
        features.stable_y[row_slice],
        features.positive_y[row_slice],
        features.large_tail_y[row_slice],
        config.model,
    )


def feature_slice(features: FeatureBundle, pos: int, action_count: int) -> np.ndarray:
    return features.x[pos * action_count : (pos + 1) * action_count]


def choose_action(data: s88.EvalData, predictions: Mapping[str, np.ndarray], mode: str) -> str:
    scores = predictions["stable"] + 0.20 * predictions["positive"] - 0.35 * predictions["large_tail"]
    if mode == "tail_shadow":
        scores = predictions["stable"] + 0.15 * predictions["positive"] + 0.20 * predictions["large_tail"]
    best_idx = int(np.argmax(scores))
    if mode == "abstain" and float(scores[best_idx]) <= 0.0:
        return "NO_BUY"
    return data.actions[best_idx].name


def forward_shadow(data: s88.EvalData, features: FeatureBundle, config: Stage89Config) -> dict[str, Any]:
    action_count = len(data.actions)
    bundle = fit_for_position(features, len(data.period_indices), action_count, config)
    x_forward = forward_features(data, config.train_window)
    predictions = modeling.predict(bundle, x_forward)
    rankings = s88.ranking_sources(data.matrix, data.cumulative, len(data.draws))
    return {
        "target": s88.load_target(config.predict_path),
        "selectors": {
            mode: s88.forward_action_payload(data, rankings, choose_action(data, predictions, mode))
            for mode in ("abstain", "forced", "tail_shadow")
        },
    }


def forward_features(data: s88.EvalData, lookback: int) -> np.ndarray:
    scores = s88.source_scores(data.matrix, data.cumulative, len(data.draws))
    rankings = {key: s88.rank_from_scores(value) for key, value in scores.items()}
    rows = []
    for action in data.actions:
        rows.append(feature_row(data, len(data.period_indices), action, scores, rankings[action.source], lookback))
    return np.asarray(rows, dtype=np.float32)


def verdict(selectors: Mapping[str, Mapping[str, Any]], baselines: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best = max(selectors.values(), key=lambda row: (float(row["no_large_top_roi"]), float(row["roi"])))
    return {
        "production_allowed": False,
        "best_selector": best["name"],
        "best_no_large_top_roi": best["no_large_top_roi"],
        "best_roi": best["roi"],
        "beats_no_buy_on_net": bool(float(best["total_net"]) > float(baselines["NO_BUY"]["total_net"])),
        "recommendation": "shadow_only; large-prize head is diagnostic, not a buy trigger",
    }


def config_payload(config: Stage89Config, data: s88.EvalData, features: FeatureBundle) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "output_dir": str(config.output_dir),
        "action_count": len(data.actions),
        "feature_dim": int(features.x.shape[1]),
        "train_window": config.train_window,
        "refit_every": config.refit_every,
        "model": dict(modeling.config_payload(config.model)),
        "large_prize_split": "target large_tail = 1{raw_net - no_large_top_net > 0}",
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage89_deep_strategy_split_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "stage89_deep_strategy_split_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s88.DEFAULT_PREDICT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage89Config:
    return Stage89Config(args.history, args.predict, args.output_dir, int(args.eval_periods))


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
