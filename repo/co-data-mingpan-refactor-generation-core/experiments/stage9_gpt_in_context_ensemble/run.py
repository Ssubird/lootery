"""Evaluate LotteryGPT and in-context table ensemble rankings."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report
from co_data_mingpan.fusion.metrics import hit_count
from co_data_mingpan.models.in_context_table import build_in_context_dataset, load_in_context_checkpoint
from co_data_mingpan.models.regime_features import ALL_NUMBERS, RegimeFeatureConfig, rank_score
from co_data_mingpan.models.source_conditioning import current_source_rankings, source_rankings_by_period
from co_data_mingpan.sources.source_set import build_source_set

STAGE7_PATH = ROOT / "experiments" / "stage7_embedding_gpt" / "run.py"
STAGE8_PATH = ROOT / "experiments" / "stage8_in_context_table" / "run.py"
DEFAULT_ENSEMBLE_WEIGHTS = (0.25, 0.5, 0.75)
ADAPTIVE_WINDOW = 60
ADAPTIVE_WARMUP = 30
COMPOSITE_CUT_WEIGHTS: tuple[tuple[int, float], ...] = ((5, 0.50), (12, 0.30), (20, 0.20))


@dataclass(frozen=True)
class EnsembleConfig:
    config_path: str
    gpt_checkpoint: Path
    in_context_checkpoint: Path
    output: Path
    gpt_model_name: str
    in_context_model_name: str
    source_names: str
    native_data_source_names: str
    source_top_k: int
    validation_fraction: float
    validation_tail_limit: int | None
    temperature: float
    top_k: int
    top_p: float
    blend_weights: tuple[float, ...]


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def parse_weights(raw: str | None) -> tuple[float, ...]:
    if not raw:
        return DEFAULT_ENSEMBLE_WEIGHTS
    values = tuple(float(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("ensemble weights must not be empty")
    return values


def normalize(values: np.ndarray) -> np.ndarray:
    low = float(values.min()) if values.size else 0.0
    high = float(values.max()) if values.size else 0.0
    if high <= low + 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values - low) / (high - low)


def weighted_ranking(left: Sequence[int], right: Sequence[int], *, left_weight: float) -> tuple[int, ...]:
    left_score = normalize(rank_score(left))
    right_score = normalize(rank_score(right))
    weight = float(left_weight)
    score = weight * left_score + (1.0 - weight) * right_score
    return tuple(sorted(ALL_NUMBERS, key=lambda number: (-float(score[number - 1]), number)))


def merge_front(front: Sequence[int], back: Sequence[int], *, front_size: int) -> tuple[int, ...]:
    values: list[int] = []
    seen: set[int] = set()
    for number in [*front[:front_size], *back, *ALL_NUMBERS]:
        value = int(number)
        if value in seen:
            continue
        seen.add(value)
        values.append(value)
    return tuple(values)


def events_by_model_period(events: Sequence[RankingEvent]) -> dict[tuple[str, str], RankingEvent]:
    return {(event.model, event.period): event for event in events}


def ensemble_events(
    gpt_events: Sequence[RankingEvent],
    table_events: Sequence[RankingEvent],
    config: EnsembleConfig,
) -> list[RankingEvent]:
    by_key = events_by_model_period([*gpt_events, *table_events])
    periods = sorted(
        {
            period
            for model, period in by_key
            if model == config.gpt_model_name and (config.in_context_model_name, period) in by_key
        },
        key=int,
    )
    events: list[RankingEvent] = []
    for period in periods:
        gpt_event = by_key[(config.gpt_model_name, period)]
        table_event = by_key[(config.in_context_model_name, period)]
        events.extend(base_events(gpt_event, table_event))
        events.extend(weighted_events(gpt_event, table_event, config.blend_weights))
        events.extend(front_events(gpt_event, table_event))
    return [*events, *adaptive_events(events, config)]


def base_events(gpt_event: RankingEvent, table_event: RankingEvent) -> list[RankingEvent]:
    return [
        RankingEvent(gpt_event.period, f"gpt_{gpt_event.model}", gpt_event.ranked, gpt_event.actual),
        RankingEvent(table_event.period, f"table_{table_event.model}", table_event.ranked, table_event.actual),
    ]


def weighted_events(
    gpt_event: RankingEvent,
    table_event: RankingEvent,
    weights: Sequence[float],
) -> list[RankingEvent]:
    rows: list[RankingEvent] = []
    for weight in weights:
        label = int(round(float(weight) * 100))
        rows.append(
            RankingEvent(
                gpt_event.period,
                f"ensemble_gpt{label:02d}_table{100 - label:02d}",
                weighted_ranking(gpt_event.ranked, table_event.ranked, left_weight=float(weight)),
                gpt_event.actual,
            )
        )
    return rows


def front_events(gpt_event: RankingEvent, table_event: RankingEvent) -> list[RankingEvent]:
    rows: list[RankingEvent] = []
    for cut in (5, 8, 12):
        rows.append(RankingEvent(gpt_event.period, f"front{cut}_gpt_then_table", merge_front(gpt_event.ranked, table_event.ranked, front_size=cut), gpt_event.actual))
        rows.append(RankingEvent(gpt_event.period, f"front{cut}_table_then_gpt", merge_front(table_event.ranked, gpt_event.ranked, front_size=cut), gpt_event.actual))
    return rows


def adaptive_events(events: Sequence[RankingEvent], config: EnsembleConfig) -> list[RankingEvent]:
    models = sorted({event.model for event in events})
    baseline = f"gpt_{config.gpt_model_name}"
    if baseline not in models:
        raise ValueError(f"adaptive baseline is missing: {baseline}")
    by_key = events_by_model_period(events)
    periods = sorted({event.period for event in events}, key=int)
    rows: list[RankingEvent] = []
    for index, period in enumerate(periods):
        model = adaptive_choice(events, models, periods, index, baseline=baseline)
        selected = by_key[(model, period)]
        rows.append(RankingEvent(period, "adaptive_recent60_composite", selected.ranked, selected.actual))
    return rows


def adaptive_choice(
    events: Sequence[RankingEvent],
    models: Sequence[str],
    periods: Sequence[str],
    period_index: int,
    *,
    baseline: str,
) -> str:
    if period_index < ADAPTIVE_WARMUP:
        return baseline
    by_key = events_by_model_period(events)
    start = max(0, period_index - ADAPTIVE_WINDOW)
    previous = periods[start:period_index]
    scored = [(adaptive_score(by_key, model, previous), model) for model in models]
    return sorted(scored, key=lambda row: (-row[0], row[1]))[0][1]


def adaptive_score(by_key: Mapping[tuple[str, str], RankingEvent], model: str, periods: Sequence[str]) -> float:
    values = []
    for period in periods:
        event = by_key.get((model, period))
        if event is not None:
            values.append(composite_hit_score(event))
    if not values:
        return float("-inf")
    return float(np.mean(values))


def composite_hit_score(event: RankingEvent) -> float:
    return sum(float(weight) * hit_count(event.ranked[:cut], event.actual) / float(cut) for cut, weight in COMPOSITE_CUT_WEIGHTS)


def build_gpt_events(rows: Sequence[Mapping[str, Any]], stage7: Any, config: EnsembleConfig):
    app_config = load_config(config.config_path)
    source_names = stage7.parse_source_names(config.source_names)
    source_set = build_source_set(app_config)
    source_mapping = source_rankings_by_period(source_set.historical, source_names, top_k=config.source_top_k)
    eval_config = stage7.EvalConfig(
        source_top_k=config.source_top_k,
        temperature=config.temperature,
        top_k=config.top_k,
        top_p=config.top_p,
        validation_fraction=config.validation_fraction,
        validation_tail_limit=config.validation_tail_limit,
        blend_weights=(0.25, 0.5, 0.75),
    )
    events, split, coverage_mapping = stage7.build_events(
        rows=rows,
        checkpoint=config.gpt_checkpoint,
        source_mapping=source_mapping,
        config=eval_config,
        regime_config=RegimeFeatureConfig(source_cut=config.source_top_k),
    )
    current = stage7.current_prediction(
        rows=rows,
        checkpoint=config.gpt_checkpoint,
        current_sources=current_source_rankings(source_set, source_names, top_k=config.source_top_k),
        config=eval_config,
        regime_config=RegimeFeatureConfig(source_cut=config.source_top_k),
    )
    return events, split, coverage_mapping, current


def build_table_events(rows: Sequence[Mapping[str, Any]], stage8: Any, config: EnsembleConfig):
    app_config = load_config(config.config_path)
    args = SimpleNamespace(
        config=config.config_path,
        source_names=config.source_names,
        native_data_source_names=config.native_data_source_names,
        source_top_k=config.source_top_k,
        validation_tail_limit=config.validation_tail_limit,
    )
    sources = stage8.build_source_maps(app_config, rows, args)
    model, history = load_in_context_checkpoint(config.in_context_checkpoint)
    dataset = build_in_context_dataset(rows, model.config, feature_rankings_by_period=sources.feature_mapping)
    events = stage8.build_events(model, dataset, history, sources.external_mapping, args)
    current = stage8.current_prediction(args, config.in_context_checkpoint, sources)
    return events, history, sources.feature_mapping, current


def current_ensemble(
    gpt_current: Mapping[str, Sequence[int]],
    table_current: Mapping[str, Sequence[int]],
    config: EnsembleConfig,
    *,
    adaptive_model_name: str | None = None,
) -> dict[str, list[int]]:
    gpt = tuple(gpt_current[config.gpt_model_name])
    table = tuple(table_current[config.in_context_model_name])
    result = {
        f"gpt_{config.gpt_model_name}": list(gpt[:20]),
        f"table_{config.in_context_model_name}": list(table[:20]),
    }
    for weight in config.blend_weights:
        label = int(round(float(weight) * 100))
        result[f"ensemble_gpt{label:02d}_table{100 - label:02d}"] = list(weighted_ranking(gpt, table, left_weight=float(weight))[:20])
    for cut in (5, 8, 12):
        result[f"front{cut}_gpt_then_table"] = list(merge_front(gpt, table, front_size=cut)[:20])
        result[f"front{cut}_table_then_gpt"] = list(merge_front(table, gpt, front_size=cut)[:20])
    if adaptive_model_name:
        result["adaptive_recent60_composite"] = list(result[adaptive_model_name])
    return result


def run(config: EnsembleConfig) -> dict[str, Any]:
    stage7 = load_experiment_module(STAGE7_PATH, "stage7_embedding_gpt_run")
    stage8 = load_experiment_module(STAGE8_PATH, "stage8_in_context_table_run")
    app_config = load_config(config.config_path)
    rows = read_json(app_config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    gpt_events, gpt_split, gpt_coverage, gpt_current = build_gpt_events(rows, stage7, config)
    table_events, table_history, table_coverage, table_current = build_table_events(rows, stage8, config)
    events = ensemble_events(gpt_events, table_events, config)
    periods = sorted({event.period for event in events}, key=int)
    current_adaptive = adaptive_current_model(events, config)
    payload = {
        "config": report_config(config),
        "split": {"gpt": gpt_split, "in_context": table_history, "period_count": len(periods)},
        "source_coverage": {"gpt": len(gpt_coverage), "in_context": len(table_coverage)},
        "reports": {
            "full": ranking_report(events, cuts=(5, 8, 12, 20), baseline_name=f"gpt_{config.gpt_model_name}"),
            "last60": ranking_report(events, cuts=(5, 8, 12, 20), window=60, baseline_name=f"gpt_{config.gpt_model_name}"),
            "last120": ranking_report(events, cuts=(5, 8, 12, 20), window=120, baseline_name=f"gpt_{config.gpt_model_name}"),
            "last240": ranking_report(events, cuts=(5, 8, 12, 20), window=240, baseline_name=f"gpt_{config.gpt_model_name}"),
        },
        "current_prediction": current_ensemble(gpt_current, table_current, config, adaptive_model_name=current_adaptive),
    }
    config.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(config.output, payload)
    return payload


def adaptive_current_model(events: Sequence[RankingEvent], config: EnsembleConfig) -> str:
    models = sorted({event.model for event in events if event.model != "adaptive_recent60_composite"})
    baseline = f"gpt_{config.gpt_model_name}"
    periods = sorted({event.period for event in events}, key=int)
    return adaptive_choice(events, models, periods, len(periods), baseline=baseline)


def report_config(config: EnsembleConfig) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "gpt_checkpoint": str(config.gpt_checkpoint),
        "in_context_checkpoint": str(config.in_context_checkpoint),
        "gpt_model_name": config.gpt_model_name,
        "in_context_model_name": config.in_context_model_name,
        "source_names": config.source_names,
        "native_data_source_names": config.native_data_source_names,
        "source_top_k": config.source_top_k,
        "blend_weights": list(config.blend_weights),
    }


def parse_args(argv: list[str] | None = None) -> EnsembleConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--gpt-checkpoint", type=Path, required=True)
    parser.add_argument("--in-context-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpt-model-name", default="set_head_source")
    parser.add_argument("--in-context-model-name", default="in_context_source")
    parser.add_argument("--source-names", default="data_line,residual_attention_line")
    parser.add_argument("--native-data-source-names", default="short_frequency,medium_frequency,omission,repeat_neighbor")
    parser.add_argument("--source-top-k", type=int, default=12)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-tail-limit", type=int, default=240)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--ensemble-weights", default="0.25,0.5,0.75")
    args = parser.parse_args(argv)
    return EnsembleConfig(
        config_path=args.config,
        gpt_checkpoint=args.gpt_checkpoint,
        in_context_checkpoint=args.in_context_checkpoint,
        output=args.output,
        gpt_model_name=args.gpt_model_name,
        in_context_model_name=args.in_context_model_name,
        source_names=args.source_names,
        native_data_source_names=args.native_data_source_names,
        source_top_k=args.source_top_k,
        validation_fraction=args.validation_fraction,
        validation_tail_limit=args.validation_tail_limit,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        blend_weights=parse_weights(args.ensemble_weights),
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
