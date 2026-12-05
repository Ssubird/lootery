"""Optimize MLA/baseline source weights with real historical rewards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.data.repositories import LotteryHistoryRepository
from co_data_mingpan.evaluation.baselines import BaselineConfig, builtin_rankers
from co_data_mingpan.evaluation.roi_backtest import bet_summary, evaluate_play_plan
from co_data_mingpan.models.dataset import build_sequence_samples, latest_context, samples_to_arrays
from co_data_mingpan.models.latent_history import load_checkpoint, predict_probabilities, rank_from_probabilities
from co_data_mingpan.models.offline_policy_grpo import (
    OfflineGRPOConfig,
    blend_probabilities,
    optimize_source_weights,
    summarize_probabilities,
)
from co_data_mingpan.sampler.bet_builder import PlayPlanConfig, build_default_play_plan
from co_data_mingpan.sampler.ticket_sampler import probabilities_from_ranking


DEFAULT_SOURCES = ("mla", "omission_gap", "cold_w32", "hot_cold_blend_w32", "hot_w32", "recent_decay_hl20")


def source_arrays(
    *,
    config_path: str,
    checkpoint: Path,
    context_window: int,
    mtp_steps: int,
    source_names: Sequence[str],
) -> dict[str, Any]:
    config = load_config(config_path)
    rows = read_json(config.paths.predict_data)
    samples = build_sequence_samples(rows, context_window=context_window, mtp_steps=mtp_steps)
    arrays = samples_to_arrays(samples)
    model, history = load_checkpoint(checkpoint, map_location="cpu")
    train_size = int(history["train_size"])
    periods = tuple(str(period) for period in arrays.periods[train_size:])
    contexts = arrays.contexts[train_size:]
    labels = arrays.future_targets[train_size:, 0, :]
    model_probs = model_probability_matrix(model, contexts)
    draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()
    draw_index = {draw.period: index for index, draw in enumerate(draws)}
    sources = []
    names = []
    for name in source_names:
        if name == "mla":
            sources.append(model_probs)
            names.append(name)
            continue
        sources.append(baseline_probability_matrix(name, periods, draws, draw_index))
        names.append(name)
    return {
        "config": config,
        "rows": rows,
        "draws": draws,
        "periods": periods,
        "labels": labels,
        "source_names": tuple(names),
        "source_probabilities": np.stack(sources).astype(np.float64),
        "model": model,
        "history": history,
    }


def model_probability_matrix(model: Any, contexts: np.ndarray) -> np.ndarray:
    rows = []
    for context in contexts:
        rows.append(predict_probabilities(model, context, device="cpu"))
    return np.stack(rows).astype(np.float64)


def baseline_probability_matrix(name: str, periods: Sequence[str], draws: Sequence[Any], draw_index: dict[str, int]) -> np.ndarray:
    rankers = builtin_rankers(BaselineConfig(windows=(16, 32, 64)))
    if name not in rankers:
        raise ValueError(f"unknown baseline source: {name}. Available: {sorted(rankers)}")
    ranker = rankers[name]
    probs = []
    for period in periods:
        train = draws[: draw_index[str(period)]]
        probs.append(probabilities_from_ranking(ranker(train, str(period))))
    return np.stack(probs).astype(np.float64)


def split_indices(period_count: int, test_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    if period_count < 4:
        raise ValueError("need at least four validation periods")
    test_count = max(1, int(round(period_count * test_fraction)))
    tune_count = period_count - test_count
    if tune_count <= 0:
        raise ValueError("test_fraction leaves no tuning periods")
    return np.arange(tune_count), np.arange(tune_count, period_count)


def evaluate_roi_rows(
    probabilities: np.ndarray,
    periods: Sequence[str],
    draws: Sequence[Any],
    *,
    multiplier: int,
    single_count: int,
    candidate_count: int,
) -> dict[str, Any]:
    draw_map = {draw.period: draw for draw in draws}
    draw_positions = {draw.period: index for index, draw in enumerate(draws)}
    rows = []
    for row_index, period in enumerate(periods):
        draw = draw_map[str(period)]
        prior_draws = draws[: draw_positions[str(period)]]
        ranking = rank_from_probabilities(probabilities[row_index], top_k=80)
        plan = build_default_play_plan(
            probabilities[row_index],
            draws=prior_draws,
            config=PlayPlanConfig(multiplier=multiplier, single_count=single_count, candidate_count=candidate_count, seed=20260513 + row_index),
        )
        rows.append(evaluate_play_plan(period=str(period), actual_numbers=draw.numbers, ranking=ranking, plan=plan, multiplier=multiplier))
    return {
        "singles": bet_summary([row["singles"] for row in rows]),
        "dantuo": bet_summary([row["dantuo"] for row in rows]),
        "recent_periods": rows[-10:],
    }


def current_prediction(payload: Mapping[str, Any], weights: Mapping[str, float], source_names: Sequence[str], *, multiplier: int) -> dict[str, Any]:
    config = payload["config"]
    rows = payload["rows"]
    draws = payload["draws"]
    model = payload["model"]
    context = latest_context(rows, context_window=model.config.context_window)
    current_sources = []
    for name in source_names:
        if name == "mla":
            current_sources.append(predict_probabilities(model, context, device="cpu"))
        else:
            ranker = builtin_rankers(BaselineConfig(windows=(16, 32, 64)))[name]
            current_sources.append(probabilities_from_ranking(ranker(draws, str(int(draws[-1].period) + 1))))
    weight_arr = np.asarray([float(weights[name]) for name in source_names], dtype=np.float64)
    probs = blend_probabilities(np.stack(current_sources)[:, None, :], weight_arr)[0]
    ranking = rank_from_probabilities(probs, top_k=80)
    plan = build_default_play_plan(probs, draws=draws, config=PlayPlanConfig(multiplier=multiplier, single_count=12, candidate_count=2500))
    return {
        "target_period": str((read_json(config.paths.predict_data)[-1] or {}).get("period", "")),
        "weights": dict(weights),
        "top5": list(ranking[:5]),
        "top8": list(ranking[:8]),
        "top12": list(ranking[:12]),
        "top20": list(ranking[:20]),
        "tickets": plan,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    sources = tuple(part.strip() for part in args.sources.split(",") if part.strip())
    payload = source_arrays(
        config_path=args.config,
        checkpoint=args.checkpoint,
        context_window=args.context_window,
        mtp_steps=args.mtp_steps,
        source_names=sources,
    )
    tune_idx, test_idx = split_indices(len(payload["periods"]), args.test_fraction)
    probs = payload["source_probabilities"]
    labels = payload["labels"]
    result = optimize_source_weights(
        payload["source_names"],
        probs[:, tune_idx, :],
        labels[tune_idx],
        OfflineGRPOConfig(iterations=args.iterations, group_size=args.group_size, seed=args.seed),
    )
    weight_arr = np.asarray([result.weights[name] for name in payload["source_names"]], dtype=np.float64)
    test_probs = blend_probabilities(probs[:, test_idx, :], weight_arr)
    tune_probs = blend_probabilities(probs[:, tune_idx, :], weight_arr)
    report = {
        "config": json_safe_args(args),
        "source_names": list(payload["source_names"]),
        "optimized_weights": dict(result.weights),
        "optimization_reward": result.reward,
        "trace_tail": list(result.trace[-10:]),
        "tune_period_range": [payload["periods"][int(tune_idx[0])], payload["periods"][int(tune_idx[-1])]],
        "test_period_range": [payload["periods"][int(test_idx[0])], payload["periods"][int(test_idx[-1])]],
        "tune_summary": summarize_probabilities(tune_probs, labels[tune_idx]),
        "test_summary": summarize_probabilities(test_probs, labels[test_idx]),
        "source_test_summary": {
            name: summarize_probabilities(probs[index, test_idx, :], labels[test_idx])
            for index, name in enumerate(payload["source_names"])
        },
        "test_roi": evaluate_roi_rows(
            test_probs,
            [payload["periods"][int(index)] for index in test_idx],
            payload["draws"],
            multiplier=args.multiplier,
            single_count=args.single_count,
            candidate_count=args.candidate_count,
        ),
        "current_prediction": current_prediction(payload, result.weights, payload["source_names"], multiplier=args.multiplier),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "stage4_policy_grpo_report.json"
    write_json(path, report)
    return {
        "json": str(path),
        "weights": report["optimized_weights"],
        "test_top12": report["test_summary"]["top12"],
        "test_roi_singles": report["test_roi"]["singles"],
        "current_top12": report["current_prediction"]["top12"],
    }


def json_safe_args(args: argparse.Namespace) -> dict[str, Any]:
    result = {}
    for key, value in vars(args).items():
        result[key] = str(value) if isinstance(value, Path) else value
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--context-window", type=int, default=64)
    parser.add_argument("--mtp-steps", type=int, default=3)
    parser.add_argument("--sources", default=",".join(DEFAULT_SOURCES))
    parser.add_argument("--test-fraction", type=float, default=0.5)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--single-count", type=int, default=12)
    parser.add_argument("--candidate-count", type=int, default=800)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage4_policy_grpo")
    args = parser.parse_args(argv)
    print(json.dumps(run(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
