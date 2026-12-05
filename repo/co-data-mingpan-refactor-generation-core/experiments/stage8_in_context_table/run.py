"""Train and evaluate a TabPFN-style in-context table set predictor.

DEPRECATED: the v13 ensemble study (reports/experiments/.../v13_gpt_in_context_ensemble_*)
concluded the in-context table predictor is not strong enough to replace the
GPT main line on its own. It remains here as an opt-in candidate pool feeding
stage9_gpt_in_context_ensemble and stage14_rank_portfolio.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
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
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.in_context_table import (
    InContextConfig,
    build_in_context_dataset,
    current_in_context_sample,
    predict_in_context_probabilities,
    save_in_context_checkpoint,
    train_in_context_model,
)
from co_data_mingpan.models.lottery_gpt_native_sources import (
    DEFAULT_NATIVE_DATA_SOURCES,
    current_native_data_rankings,
    native_data_rankings_by_period,
    parse_native_data_source_names,
)
from co_data_mingpan.models.regime_features import RegimeFeatureConfig, RegimeRerankWeights, regime_rerank
from co_data_mingpan.models.source_conditioning import DEFAULT_CONDITIONING_SOURCES, current_source_rankings, source_coverage_report, source_rankings_by_period
from co_data_mingpan.sources.source_set import build_source_set


@dataclass(frozen=True)
class SourceMaps:
    feature_mapping: dict[str, tuple[tuple[int, ...], ...]]
    external_mapping: dict[str, tuple[tuple[int, ...], ...]]
    current_feature_sources: tuple[tuple[int, ...], ...]
    current_external_sources: tuple[tuple[int, ...], ...]


def parse_names(raw: str | None, default: Sequence[str]) -> tuple[str, ...]:
    if not raw:
        return tuple(default)
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def ranking_from_probabilities(probabilities: Sequence[float]) -> tuple[int, ...]:
    values = np.asarray(probabilities, dtype=np.float64)
    return tuple(int(index + 1) for index in np.argsort(-values))


def build_source_maps(app_config, rows: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> SourceMaps:
    source_set = build_source_set(app_config)
    external_names = parse_names(args.source_names, DEFAULT_CONDITIONING_SOURCES)
    native_names = parse_native_data_source_names(args.native_data_source_names)
    external = source_rankings_by_period(source_set.historical, external_names, top_k=args.source_top_k)
    native = native_data_rankings_by_period(rows, native_names, top_k=args.source_top_k)
    current_external = current_source_rankings(source_set, external_names, top_k=args.source_top_k)
    current_native = current_native_data_rankings(rows, native_names, top_k=args.source_top_k)
    return SourceMaps(
        feature_mapping=merge_period_rankings(external, native),
        external_mapping=external,
        current_feature_sources=tuple([*current_external, *current_native]),
        current_external_sources=current_external,
    )


def merge_period_rankings(*mappings) -> dict[str, tuple[tuple[int, ...], ...]]:
    periods = sorted({period for mapping in mappings for period in mapping}, key=str)
    return {period: tuple(row for mapping in mappings for row in mapping.get(period, ())) for period in periods}


def build_model_config(args: argparse.Namespace) -> InContextConfig:
    return InContextConfig(
        support_size=args.support_size,
        min_history=args.min_history,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        early_stopping_patience=args.early_stopping_patience,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    app_config = load_config(args.config)
    rows = read_json(app_config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    sources = build_source_maps(app_config, rows, args)
    model_config = build_model_config(args)
    dataset = build_in_context_dataset(rows, model_config, feature_rankings_by_period=sources.feature_mapping)
    model, history = train_in_context_model(dataset, model_config, validation_fraction=args.validation_fraction, device=args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "stage8_in_context_model.pt"
    save_in_context_checkpoint(checkpoint, model, history)
    events = build_events(model, dataset, history, sources.external_mapping, args)
    payload = build_report(args, checkpoint, dataset, events, history, sources)
    write_outputs(args.output_dir, payload)
    return {"checkpoint": str(checkpoint), "best_val_loss": history.get("best_val_loss"), "current_prediction": payload["current_prediction"]}


def build_events(
    model,
    dataset,
    history: Mapping[str, Any],
    external_mapping: Mapping[str, Sequence[Sequence[int]]],
    args: argparse.Namespace,
) -> list[RankingEvent]:
    start = validation_start(dataset, history, args.validation_tail_limit)
    events: list[RankingEvent] = []
    regime_config = RegimeFeatureConfig(source_cut=args.source_top_k)
    for sample_index in range(start, len(dataset)):
        period = dataset.periods[sample_index]
        probabilities = predict_in_context_probabilities(
            model,
            dataset.support_features[sample_index],
            dataset.support_labels[sample_index],
            dataset.query_features[sample_index],
        )
        ranking = ranking_from_probabilities(probabilities)
        actual = frozenset(dataset.actual_numbers[sample_index])
        events.append(RankingEvent(period, "in_context", ranking, actual))
        reranked, _diag = source_rerank(ranking, external_mapping.get(period), dataset, sample_index, regime_config)
        events.append(RankingEvent(period, "in_context_source", reranked, actual))
    return events


def source_rerank(ranking, source_rankings, dataset, sample_index: int, regime_config: RegimeFeatureConfig):
    history_draws = [dataset.actual_numbers[index] for index in range(sample_index)]
    weights = RegimeRerankWeights(base=1.0, source=1.25, short_momentum=0.0, mean_reversion=0.0, omission=0.0, zone_balance=0.0, last_draw_neighbor=0.0)
    return regime_rerank(ranking, history_draws, source_rankings=source_rankings, config=regime_config, weights=weights)


def validation_start(dataset, history: Mapping[str, Any], tail_limit: int | None) -> int:
    train_size = int(history.get("train_size") or 0)
    if tail_limit is None:
        return train_size
    return max(train_size, len(dataset) - int(tail_limit))


def build_report(args, checkpoint: Path, dataset, events: Sequence[RankingEvent], history, sources: SourceMaps) -> dict[str, Any]:
    periods = sorted({event.period for event in events}, key=int)
    return {
        "config": report_config(args, checkpoint),
        "history": history,
        "split": {"dataset_size": len(dataset), "train_size": history.get("train_size"), "validation_period_count": len(periods)},
        "source_coverage": source_coverage_report(sources.feature_mapping, dataset.periods),
        "reports": {
            "full": ranking_report(events, cuts=(5, 8, 12, 20), baseline_name="in_context"),
            "last60": ranking_report(events, cuts=(5, 8, 12, 20), window=60, baseline_name="in_context"),
            "last120": ranking_report(events, cuts=(5, 8, 12, 20), window=120, baseline_name="in_context"),
            "last240": ranking_report(events, cuts=(5, 8, 12, 20), window=240, baseline_name="in_context"),
        },
        "current_prediction": current_prediction(args, checkpoint, sources),
    }


def report_config(args, checkpoint: Path) -> dict[str, Any]:
    return {
        "checkpoint": str(checkpoint),
        "config": args.config,
        "support_size": args.support_size,
        "min_history": args.min_history,
        "source_names": parse_names(args.source_names, DEFAULT_CONDITIONING_SOURCES),
        "native_data_source_names": parse_native_data_source_names(args.native_data_source_names),
        "source_top_k": args.source_top_k,
    }


def current_prediction(args, checkpoint: Path, sources: SourceMaps) -> dict[str, Any]:
    from co_data_mingpan.models.in_context_table import load_in_context_checkpoint

    model, _history = load_in_context_checkpoint(checkpoint)
    app_config = load_config(args.config)
    rows = read_json(app_config.paths.predict_data)
    support_x, support_y, query_x = current_in_context_sample(
        rows,
        model.config,
        feature_rankings_by_period=sources.feature_mapping,
        current_source_rankings=sources.current_feature_sources,
    )
    ranking = ranking_from_probabilities(predict_in_context_probabilities(model, support_x, support_y, query_x))
    settled = settled_rows(rows)
    reranked, _diag = regime_rerank(
        ranking,
        [row_numbers(row) for row in settled],
        source_rankings=sources.current_external_sources,
        config=RegimeFeatureConfig(source_cut=args.source_top_k),
        weights=RegimeRerankWeights(base=1.0, source=1.25, short_momentum=0.0, mean_reversion=0.0, omission=0.0, zone_balance=0.0, last_draw_neighbor=0.0),
    )
    return {"in_context": list(ranking[:20]), "in_context_source": list(reranked[:20])}


def write_outputs(output_dir: Path, payload: Mapping[str, Any]) -> None:
    write_json(output_dir / "stage8_in_context_report.json", payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage8_in_context_table")
    parser.add_argument("--support-size", type=int, default=24)
    parser.add_argument("--min-history", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--dim-feedforward", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-tail-limit", type=int, default=240)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--source-names", default="data_line,residual_attention_line")
    parser.add_argument("--native-data-source-names", default=",".join(DEFAULT_NATIVE_DATA_SOURCES))
    parser.add_argument("--source-top-k", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260516)
    args = parser.parse_args(argv)
    print(json.dumps(run(args), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
