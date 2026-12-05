"""Focused anchor-center model.

This experiment trains a per-number model for the user's anchor objective:
a center number succeeds when n-1, n, or n+1 appears in the draw.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from co_data_mingpan.anchor_pipeline.anchor_features import (
    FEATURE_KEYS,
    NUMBER_MAX,
    AnchorRow,
    actual_history,
    anchor_band,
    anchor_success,
    build_anchor_row,
    copy_text,
    inside,
    latest_daily_period,
    load_daily_reports,
    number_range,
    read_json,
)
from co_data_mingpan.anchor_pipeline.anchor_first_lab import STATIC_WEIGHTS, evaluate_anchor_choice
from co_data_mingpan.anchor_pipeline.anchor_objective_mainline import (
    MAINLINE_STATIC_WEIGHTS,
    UPSTREAM_FEATURE_KEYS,
    add_upstream_features,
    load_upstream_decisions,
)
from co_data_mingpan.anchor_pipeline.focused_anchor_report import (
    REPORT_BASENAME,
    best_strategy_name,
    build_payload,
    write_outputs,
)
from co_data_mingpan.anchor_pipeline.focused_anchor_null import (
    random_band_expected,
    summarize_with_lift,
    unconstrained_band_expected,
)
from co_data_mingpan.anchor_pipeline.focused_anchor_signals import (
    SIGNAL_VARIANTS as SOURCE_ANCHOR_VARIANTS,
    SourceAnchorSignals,
    load as load_source_anchor_signals,
)
from co_data_mingpan.evaluation.lockbox_gateway import load_research_history

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = ROOT / "reports" / REPORT_BASENAME
DEFAULT_HISTORY = ROOT / "data" / "raw" / "keno8_history.json"
DEFAULT_LOCKBOX_AUDIT = ROOT / "reports" / "audit" / "evidence_lockbox.jsonl"
LOCKBOX_PERIODS = 120
DEFAULT_UPSTREAM_DECISION = ROOT / "reports" / "experiments" / "live_forecast" / "live_forecast.json"
DEFAULT_SOURCE_ANCHOR_REPORT = ROOT / "reports" / "source_anchor_pipeline" / "source_anchor_pipeline.json"

RECENT_WINDOW = 12
SHORT_WINDOW = 6
ML_MIN_TRAIN = 10
SPREAD_DISTANCE = 4
TOP_LIMIT = 30
COUNTS = (2, 3, 5)
FROZEN_CHAMPIONS = {
    "top2": "anchor_mainline_static_spread",
    "top3": "focused_static_spread",
    "top5": "anchor_first_static_spread",
}

SOURCE_ANCHOR_FEATURE_KEYS = tuple(
    key
    for prefix in (*SOURCE_ANCHOR_VARIANTS.values(), "source_anchor_consensus")
    for key in (f"{prefix}_exact", f"{prefix}_nei")
)
FOCUSED_FEATURE_KEYS = (*FEATURE_KEYS, *UPSTREAM_FEATURE_KEYS, *SOURCE_ANCHOR_FEATURE_KEYS)
FOCUSED_STATIC_WEIGHTS = {key: float(MAINLINE_STATIC_WEIGHTS.get(key, 0.0)) for key in FOCUSED_FEATURE_KEYS}
FOCUSED_STATIC_WEIGHTS.update(
    {
        "source_anchor_upstream_exact": 1.55,
        "source_anchor_upstream_nei": 0.85,
        "source_anchor_cold_exact": 1.2,
        "source_anchor_cold_nei": 0.75,
        "source_anchor_neighbor_exact": 1.0,
        "source_anchor_neighbor_nei": 0.9,
        "source_anchor_consensus_exact": 0.7,
        "source_anchor_consensus_nei": 0.42,
    }
)


@dataclass(frozen=True)
class Config:
    predict_path: Path
    history_path: Path
    lockbox_audit: Path
    archive_root: Path
    latest_daily: Path
    latest_upstream_decision: Path
    source_anchor_report: Path
    output_dir: Path
    target_count: int
    top_limit: int
    ml_min_train: int
    train_window: int
    publish_fixed: bool


@dataclass(frozen=True)
class Context:
    config: Config
    predict_rows: Sequence[Mapping[str, Any]]
    history: Sequence[tuple[str, frozenset[int], str]]
    actual_by_period: Mapping[str, set[int]]
    daily_by_period: Mapping[str, Any]
    daily_sources: Mapping[str, str]
    decisions: Mapping[str, Any]
    source_anchor: SourceAnchorSignals
    locked_periods: tuple[str, ...]
    history_data_sha: str
    development_trained_through: str


@dataclass(frozen=True)
class ModelSpec:
    kind: str
    min_distance: int
    blend_static: bool


@dataclass(frozen=True)
class RunArtifacts:
    started: float
    periods: Sequence[str]
    rows: Sequence[AnchorRow]
    current: AnchorRow
    strategies: Mapping[str, Any]
    current_view: Mapping[str, Any]
    feature_weights: Mapping[str, Any]


Strategy = Callable[[AnchorRow, int], list[int]]


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    payload = run(config)
    write_outputs(config.output_dir, payload)
    if config.publish_fixed and config.output_dir.resolve() != DEFAULT_OUTPUT_DIR.resolve():
        write_outputs(DEFAULT_OUTPUT_DIR, payload)
    print(json.dumps(payload["recommendation"], ensure_ascii=False, indent=2))
    print(f"[OK] wrote {config.output_dir / (REPORT_BASENAME + '.json')}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="Focused anchor-center model")
    parser.add_argument("--predict", type=Path, default=ROOT / "data" / "predict" / "keno8_predict_data.json")
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--lockbox-audit", type=Path, default=DEFAULT_LOCKBOX_AUDIT)
    parser.add_argument("--archive-root", type=Path, default=ROOT / "reports" / "archive")
    parser.add_argument("--latest-daily", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json")
    parser.add_argument("--latest-upstream-decision", type=Path, default=DEFAULT_UPSTREAM_DECISION)
    parser.add_argument("--source-anchor-report", type=Path, default=DEFAULT_SOURCE_ANCHOR_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-count", type=int, default=0)
    parser.add_argument("--top-limit", type=int, default=TOP_LIMIT)
    parser.add_argument("--ml-min-train", type=int, default=ML_MIN_TRAIN)
    parser.add_argument("--train-window", type=int, default=0)
    parser.add_argument("--publish-fixed", action="store_true")
    args = parser.parse_args(argv)
    return Config(
        predict_path=args.predict,
        history_path=args.history,
        lockbox_audit=args.lockbox_audit,
        archive_root=args.archive_root,
        latest_daily=args.latest_daily,
        latest_upstream_decision=args.latest_upstream_decision,
        source_anchor_report=args.source_anchor_report,
        output_dir=args.output_dir,
        target_count=int(args.target_count),
        top_limit=int(args.top_limit),
        ml_min_train=int(args.ml_min_train),
        train_window=int(args.train_window),
        publish_fixed=bool(args.publish_fixed),
    )


def run(config: Config) -> dict[str, Any]:
    started = time.time()
    context = build_context(config)
    periods = select_periods(context)
    rows = [build_focused_row(context, period) for period in periods]
    current = build_focused_row(context, latest_daily_period(config.latest_daily, context.daily_by_period))
    strategies = evaluate_strategies(rows, config)
    artifacts = RunArtifacts(
        started=started,
        periods=periods,
        rows=rows,
        current=current,
        strategies=strategies,
        current_view=current_results(rows, current, strategies, config),
        feature_weights=feature_weight_view(rows),
    )
    return build_payload(context, artifacts)


def build_context(config: Config) -> Context:
    predict_rows = read_json(config.predict_path)
    research = load_research_history(
        config.history_path,
        experiment_id="focused-anchor-selector-v1",
        audit_log=config.lockbox_audit,
        last_n_periods=LOCKBOX_PERIODS,
    )
    development = set(research.development_periods)
    history = tuple(row for row in actual_history(predict_rows) if row[0] in development)
    validate_development_actuals(history, research.development_actuals())
    actual_by_period = {period: set(numbers) for period, numbers, _ in history}
    daily_by_period, daily_sources = load_daily_reports(config.archive_root, config.latest_daily)
    return Context(
        config=config,
        predict_rows=predict_rows,
        history=history,
        actual_by_period=actual_by_period,
        daily_by_period=daily_by_period,
        daily_sources=daily_sources,
        decisions=load_upstream_decisions(config.archive_root, config.latest_upstream_decision),
        source_anchor=load_source_anchor_signals(config.source_anchor_report),
        locked_periods=research.locked_periods,
        history_data_sha=research.data_sha,
        development_trained_through=research.trained_through,
    )


def validate_development_actuals(
    history: Sequence[tuple[str, frozenset[int], str]],
    expected: Mapping[str, set[int]],
) -> None:
    mismatched = [period for period, numbers, _ in history if set(numbers) != expected.get(period)]
    if mismatched:
        raise ValueError(f"predict history disagrees with gated raw history: {mismatched[:10]}")


def select_periods(context: Context) -> list[str]:
    complete = complete_source_anchor_periods(context.source_anchor)
    periods = sorted(
        [
            period
            for period in context.daily_by_period
            if period in context.actual_by_period and period in context.decisions and period in complete
        ],
        key=int,
    )
    if context.config.target_count > 0:
        periods = periods[-context.config.target_count :]
    if not periods:
        raise ValueError("no settled periods with daily, upstream, source-anchor, and actual data")
    return periods


def complete_source_anchor_periods(signals: SourceAnchorSignals) -> set[str]:
    return {
        period
        for period, variants in signals.historical.items()
        if set(SOURCE_ANCHOR_VARIANTS).issubset(variants)
    }


def build_focused_row(context: Context, period: str) -> AnchorRow:
    if period not in context.daily_by_period:
        raise ValueError(f"missing daily report for {period}")
    if period not in context.decisions:
        raise ValueError(f"missing upstream-ranker decision for {period}")
    daily = context.daily_by_period[period]
    source = context.daily_sources.get(period, "")
    actual = context.actual_by_period.get(period)
    base = build_anchor_row(period, daily, context.history, actual, source)
    with_upstream = add_upstream_features(base, context.decisions[period], context.config.top_limit)
    return add_source_anchor_features(
        with_upstream,
        source_anchor_tickets(context.source_anchor, period),
    )


def source_anchor_tickets(signals: SourceAnchorSignals, period: str) -> Mapping[str, tuple[int, ...]]:
    if period == signals.current_period:
        return signals.current
    tickets = signals.historical.get(period)
    if tickets is None or not set(SOURCE_ANCHOR_VARIANTS).issubset(tickets):
        raise ValueError(f"missing complete source-anchor tickets for {period}")
    return tickets


def add_source_anchor_features(row: AnchorRow, tickets: Mapping[str, tuple[int, ...]]) -> AnchorRow:
    features = {number: {**row.features[number], **zero_source_anchor()} for number in number_range()}
    labels = {number: list(row.labels.get(number, ())) for number in number_range()}
    for variant, prefix in SOURCE_ANCHOR_VARIANTS.items():
        for center in tickets[variant]:
            mark_source_anchor_center(features, labels, center, prefix, variant)
    return AnchorRow(
        period=row.period,
        date=row.date,
        source=f"{row.source} | source-anchor focused inputs",
        features=features,
        labels={number: tuple(values) for number, values in labels.items()},
        line_order=row.line_order,
        actual=row.actual,
    )


def zero_source_anchor() -> dict[str, float]:
    return {key: 0.0 for key in SOURCE_ANCHOR_FEATURE_KEYS}


def mark_source_anchor_center(
    features: dict[int, dict[str, float]],
    labels: dict[int, list[str]],
    center: int,
    prefix: str,
    variant: str,
) -> None:
    if inside(center):
        features[center][f"{prefix}_exact"] += 1.0
        features[center]["source_anchor_consensus_exact"] += 1.0
        labels[center].append(f"{variant}:exact")
    for candidate in (center - 1, center + 1):
        if inside(candidate):
            features[candidate][f"{prefix}_nei"] += 1.0
            features[candidate]["source_anchor_consensus_nei"] += 1.0
            labels[candidate].append(f"{variant}:neighbor")


def evaluate_strategies(rows: Sequence[AnchorRow], config: Config) -> dict[str, Any]:
    model_cache: dict[tuple[str, int], Any] = {}
    output = {
        "anchor_first_static_spread": fixed_result(rows, lambda row, count: choose_by_weights(row, STATIC_WEIGHTS, count, SPREAD_DISTANCE)),
        "anchor_mainline_static_spread": fixed_result(
            rows,
            lambda row, count: choose_by_weights(row, MAINLINE_STATIC_WEIGHTS, count, SPREAD_DISTANCE),
        ),
        "focused_static_spread": fixed_result(
            rows,
            lambda row, count: choose_by_weights(row, FOCUSED_STATIC_WEIGHTS, count, SPREAD_DISTANCE),
        ),
    }
    output["focused_logit_spread"] = rolling_model_result(
        rows, config, ModelSpec("logit", SPREAD_DISTANCE, False), model_cache=model_cache,
    )
    output["focused_forest_spread"] = rolling_model_result(
        rows, config, ModelSpec("forest", SPREAD_DISTANCE, False), model_cache=model_cache,
    )
    output["focused_blend_spread"] = rolling_model_result(
        rows, config, ModelSpec("logit", SPREAD_DISTANCE, True), model_cache=model_cache,
    )
    output["anchor_first_static_spread"]["top5"]["audit_rows"] = [
        evaluate_anchor_choice(row, choose_by_weights(row, STATIC_WEIGHTS, 5, SPREAD_DISTANCE))
        for row in rows
    ]
    attach_common_window_summaries(output)
    return output


def attach_common_window_summaries(strategies: Mapping[str, Any]) -> None:
    for count in COUNTS:
        key = f"top{count}"
        period_sets = [
            {str(row["period"]) for row in result[key]["recent_rows"]}
            for result in strategies.values()
            if result[key]["recent_rows"]
        ]
        common = set.intersection(*period_sets) if period_sets else set()
        if not common:
            raise ValueError(f"focused anchor model has no common evaluation window for {key}")
        for result in strategies.values():
            rows = [row for row in result[key]["recent_rows"] if str(row["period"]) in common]
            result[key]["common_window_summary"] = summarize_with_lift(rows, count)
            result[key]["common_window_periods"] = sorted(common, key=int)


def fixed_result(rows: Sequence[AnchorRow], chooser: Strategy) -> dict[str, Any]:
    return {f"top{count}": result_for(rows, chooser, count) for count in COUNTS}


def result_for(rows: Sequence[AnchorRow], chooser: Strategy, count: int) -> dict[str, Any]:
    evaluated = [evaluate_anchor_choice(row, chooser(row, count)) for row in rows]
    return {"summary": summarize_with_lift(evaluated, count), "recent_rows": evaluated[-RECENT_WINDOW:]}


def rolling_model_result(
    rows: Sequence[AnchorRow],
    config: Config,
    spec: ModelSpec,
    *,
    model_cache: dict[tuple[str, int], Any] | None = None,
) -> dict[str, Any]:
    evaluated = {count: [] for count in COUNTS}
    cache = model_cache if model_cache is not None else {}
    for index, row in enumerate(rows):
        if index < config.ml_min_train:
            continue
        cache_key = (spec.kind, index)
        model = cache.get(cache_key)
        if model is None:
            model = train_model(training_slice(rows, index, config.train_window), spec.kind)
            cache[cache_key] = model
        scores = model_scores(row, model)
        if spec.blend_static:
            scores = blend_scores(row, scores)
        for count in COUNTS:
            anchors = choose_by_scores(scores, count, spec.min_distance)
            evaluated[count].append(evaluate_anchor_choice(row, anchors))
    return {
        f"top{count}": {"summary": summarize_with_lift(evaluated[count], count), "recent_rows": evaluated[count][-RECENT_WINDOW:]}
        for count in COUNTS
    }


def training_slice(rows: Sequence[AnchorRow], end_index: int, train_window: int) -> Sequence[AnchorRow]:
    if train_window <= 0:
        return rows[:end_index]
    return rows[max(0, end_index - train_window) : end_index]


def train_model(rows: Sequence[AnchorRow], kind: str) -> Any:
    x_rows, labels = training_matrix(rows)
    if kind == "forest":
        model = ExtraTreesClassifier(n_estimators=180, max_depth=5, min_samples_leaf=6, class_weight="balanced", random_state=42)
        return model.fit(x_rows, labels)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=800, C=0.75, class_weight="balanced", random_state=42))
    return model.fit(x_rows, labels)


def training_matrix(rows: Sequence[AnchorRow]) -> tuple[list[list[float]], list[int]]:
    x_rows: list[list[float]] = []
    labels: list[int] = []
    for row in rows:
        if row.actual is None:
            continue
        for number in number_range():
            x_rows.append(feature_vector(row, number))
            labels.append(1 if anchor_success(number, row.actual) else 0)
    if len(set(labels)) < 2:
        raise ValueError("focused anchor training needs both positive and negative labels")
    return x_rows, labels


def feature_vector(row: AnchorRow, number: int) -> list[float]:
    values = row.features[number]
    return [float(values.get(key, 0.0)) for key in FOCUSED_FEATURE_KEYS]


def model_scores(row: AnchorRow, model: Any) -> dict[int, float]:
    probabilities = model.predict_proba([feature_vector(row, number) for number in number_range()])
    return {number: float(probabilities[index][1]) for index, number in enumerate(number_range())}


def blend_scores(row: AnchorRow, ml_scores: Mapping[int, float]) -> dict[int, float]:
    static = normalized(weight_scores(row, FOCUSED_STATIC_WEIGHTS))
    ml = normalized(ml_scores)
    return {number: 0.62 * ml[number] + 0.38 * static[number] for number in number_range()}


def choose_by_weights(row: AnchorRow, weights: Mapping[str, float], count: int, min_distance: int) -> list[int]:
    return choose_by_scores(weight_scores(row, weights), count, min_distance)


def weight_scores(row: AnchorRow, weights: Mapping[str, float]) -> dict[int, float]:
    return {
        number: sum(float(weights.get(key, 0.0)) * float(row.features[number].get(key, 0.0)) for key in FOCUSED_FEATURE_KEYS)
        for number in number_range()
    }


def choose_by_scores(scores: Mapping[int, float], count: int, min_distance: int) -> list[int]:
    chosen: list[int] = []
    for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
        if min_distance and any(abs(number - existing) < min_distance for existing in chosen):
            continue
        chosen.append(number)
        if len(chosen) == count:
            return chosen
    raise ValueError(f"cannot choose {count} anchors")


def normalized(scores: Mapping[int, float]) -> dict[int, float]:
    low, high = min(scores.values()), max(scores.values())
    if high == low:
        return {number: 0.0 for number in scores}
    return {number: (float(score) - low) / (high - low) for number, score in scores.items()}


def current_results(
    rows: Sequence[AnchorRow],
    current: AnchorRow,
    strategies: Mapping[str, Any],
    config: Config,
) -> dict[str, Any]:
    if len(rows) < config.ml_min_train:
        raise ValueError(f"current focused model needs at least {config.ml_min_train} settled rows")
    fixed = {
        "anchor_first_static_spread": lambda count: choose_by_weights(current, STATIC_WEIGHTS, count, SPREAD_DISTANCE),
        "anchor_mainline_static_spread": lambda count: choose_by_weights(current, MAINLINE_STATIC_WEIGHTS, count, SPREAD_DISTANCE),
        "focused_static_spread": lambda count: choose_by_weights(current, FOCUSED_STATIC_WEIGHTS, count, SPREAD_DISTANCE),
    }
    model_views = current_model_views(rows, current)
    fixed_views = {name: current_strategy_view(current, chooser) for name, chooser in fixed.items()}
    return {
        "target_period": current.period,
        "target_date": current.date,
        "source": current.source,
        "strategies": {**fixed_views, **model_views},
        "best_strategy_by_count": {key: FROZEN_CHAMPIONS[key] for key in FROZEN_CHAMPIONS},
    }


def current_model_views(rows: Sequence[AnchorRow], current: AnchorRow) -> dict[str, Any]:
    logit_scores = model_scores(current, train_model(rows, "logit"))
    forest_scores = model_scores(current, train_model(rows, "forest"))
    return {
        "focused_logit_spread": current_strategy_view(current, lambda count: choose_by_scores(logit_scores, count, SPREAD_DISTANCE)),
        "focused_forest_spread": current_strategy_view(current, lambda count: choose_by_scores(forest_scores, count, SPREAD_DISTANCE)),
        "focused_blend_spread": current_strategy_view(current, lambda count: choose_by_scores(blend_scores(current, logit_scores), count, SPREAD_DISTANCE)),
    }


def current_strategy_view(row: AnchorRow, chooser: Callable[[int], Sequence[int]]) -> dict[str, Any]:
    return {f"top{count}": current_anchor_view(row, chooser(count)) for count in COUNTS}


def current_anchor_view(row: AnchorRow, anchors: Sequence[int]) -> dict[str, Any]:
    band = sorted({number for anchor in anchors for number in anchor_band(anchor)})
    return {
        "anchors": list(anchors),
        "band": band,
        "copy_text": copy_text(anchors),
        "band_copy_text": copy_text(band),
        "anchor_details": anchor_details(row, anchors),
    }


def anchor_details(row: AnchorRow, anchors: Sequence[int]) -> list[dict[str, Any]]:
    return [
        {
            "number": int(anchor),
            "band": anchor_band(anchor),
            "score_features": compact_features(row.features[int(anchor)]),
            "labels": list(row.labels.get(int(anchor), ()))[:10],
        }
        for anchor in anchors
    ]


def compact_features(values: Mapping[str, float]) -> dict[str, float]:
    kept = {key: round(float(value), 4) for key, value in values.items() if abs(float(value)) > 0.0}
    return dict(sorted(kept.items(), key=lambda item: (-abs(item[1]), item[0]))[:12])


def feature_weight_view(rows: Sequence[AnchorRow]) -> dict[str, Any]:
    model = train_model(rows, "logit")
    coefficients = model.named_steps["logisticregression"].coef_[0]
    pairs = sorted(zip(FOCUSED_FEATURE_KEYS, coefficients), key=lambda item: float(item[1]), reverse=True)
    return {
        "model": "logistic_regression",
        "positive_top12": [{"feature": key, "weight": round(float(value), 4)} for key, value in pairs[:12]],
        "negative_top12": [{"feature": key, "weight": round(float(value), 4)} for key, value in pairs[-12:]],
    }
