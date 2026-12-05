"""Make the upstream-ranker mainline optimize anchor hits end to end."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from co_data_mingpan.anchor_pipeline.anchor_features import (
    FEATURE_KEYS,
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
from co_data_mingpan.anchor_pipeline.anchor_first_lab import (
    STATIC_WEIGHTS,
    evaluate_anchor_choice,
    random_anchor_expected,
    random_band_expected,
)
from co_data_mingpan.anchor_pipeline.anchor_objective_models import Config, Decision

ROOT = Path(__file__).resolve().parents[3]
REPORT_BASENAME = "anchor_objective_mainline"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / REPORT_BASENAME
DEFAULT_UPSTREAM_DECISION = ROOT / "reports" / "experiments" / "live_forecast" / "live_forecast.json"
RECENT_WINDOW = 12
SHORT_WINDOW = 6
TOP_LIMIT = 30
ML_MIN_TRAIN = 10
SPREAD_DISTANCE = 4

UPSTREAM_FEATURE_KEYS = (
    "upstream_top_score",
    "upstream_top_freq",
    "upstream_top_rank_decay",
    "upstream_top_nei_score",
    "upstream_top_nei_freq",
    "upstream_main_score",
    "upstream_main_freq",
    "upstream_main_nei_score",
    "upstream_explore_score",
    "upstream_explore_nei_score",
    "upstream_source_diversity",
)
MAINLINE_KEYS = (*FEATURE_KEYS, *UPSTREAM_FEATURE_KEYS)

UPSTREAM_ONLY_WEIGHTS = {
    **{key: 0.0 for key in MAINLINE_KEYS},
    "upstream_top_score": 2.4,
    "upstream_top_rank_decay": 0.7,
    "upstream_top_nei_score": 1.2,
    "upstream_main_score": 2.8,
    "upstream_main_nei_score": 1.4,
    "upstream_explore_score": 0.7,
    "upstream_source_diversity": 0.25,
}

MAINLINE_STATIC_WEIGHTS = {
    **{key: 0.0 for key in MAINLINE_KEYS},
    **STATIC_WEIGHTS,
    "upstream_top_score": 1.8,
    "upstream_top_rank_decay": 0.55,
    "upstream_top_nei_score": 0.95,
    "upstream_main_score": 2.0,
    "upstream_main_nei_score": 1.1,
    "upstream_explore_score": 0.45,
    "upstream_source_diversity": 0.18,
}


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    payload = run(config)
    write_outputs(config.output_dir, payload)
    print(json.dumps(payload["recommendation"], ensure_ascii=False, indent=2))
    print(f"[OK] wrote {config.output_dir / (REPORT_BASENAME + '.json')}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="Anchor-objective mainline lab")
    parser.add_argument("--predict", type=Path, default=ROOT / "data" / "predict" / "keno8_predict_data.json")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "reports" / "archive")
    parser.add_argument("--latest-daily", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json")
    parser.add_argument("--latest-upstream-decision", type=Path, default=DEFAULT_UPSTREAM_DECISION)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-count", type=int, default=0)
    parser.add_argument("--top-limit", type=int, default=TOP_LIMIT)
    parser.add_argument("--ml-min-train", type=int, default=ML_MIN_TRAIN)
    args = parser.parse_args(argv)
    return Config(
        predict_path=args.predict,
        archive_root=args.archive_root,
        latest_daily=args.latest_daily,
        latest_upstream_decision=args.latest_upstream_decision,
        output_dir=args.output_dir,
        target_count=int(args.target_count),
        top_limit=int(args.top_limit),
        ml_min_train=int(args.ml_min_train),
    )


def run(config: Config) -> dict[str, Any]:
    started = time.time()
    predict_rows = read_json(config.predict_path)
    history = actual_history(predict_rows)
    actual_by_period = {period: set(numbers) for period, numbers, _ in history}
    daily_by_period, daily_sources = load_daily_reports(config.archive_root, config.latest_daily)
    decisions = load_upstream_decisions(config.archive_root, config.latest_upstream_decision)
    periods = select_periods(daily_by_period, actual_by_period, decisions, config.target_count)
    current_period = latest_daily_period(config.latest_daily, daily_by_period)
    rows = [build_row(period, daily_by_period, daily_sources, decisions, history, actual_by_period, config.top_limit) for period in periods]
    current = build_row(current_period, daily_by_period, daily_sources, decisions, history, actual_by_period, config.top_limit)
    strategies = evaluate_strategies(rows, config.ml_min_train)
    current_view = current_results(rows, current, strategies, config.ml_min_train)
    return payload(config, predict_rows, rows, current, strategies, current_view, started)


def load_upstream_decisions(archive_root: Path, latest_decision: Path) -> dict[str, Decision]:
    decisions: dict[str, Decision] = {}
    for path in archive_root.glob("*/live_forecast.json"):
        decision = read_upstream_decision(path)
        decisions[decision.period] = decision
    if latest_decision.exists():
        decision = read_upstream_decision(latest_decision)
        decisions[decision.period] = decision
    if not decisions:
        raise ValueError(f"no upstream-ranker decisions found under {archive_root}")
    return decisions


def read_upstream_decision(path: Path) -> Decision:
    payload = read_json(path)
    period = str(payload.get("target_period") or payload.get("period") or "")
    top_k = payload.get("top_k") or []
    if not period.isdigit() or len(top_k) < 3:
        raise ValueError(f"invalid upstream-ranker decision: {path}")
    return Decision(period=period, source=str(path), payload=payload)


def select_periods(
    daily_by_period: Mapping[str, Any],
    actual_by_period: Mapping[str, set[int]],
    decisions: Mapping[str, Decision],
    target_count: int,
) -> list[str]:
    periods = sorted([p for p in daily_by_period if p in actual_by_period and p in decisions], key=int)
    if target_count > 0:
        periods = periods[-target_count:]
    if not periods:
        raise ValueError("no settled periods with daily and upstream-ranker decisions")
    return periods


def build_row(
    period: str,
    daily_by_period: Mapping[str, Any],
    daily_sources: Mapping[str, str],
    decisions: Mapping[str, Decision],
    history: Sequence[tuple[str, frozenset[int], str]],
    actual_by_period: Mapping[str, set[int]],
    top_limit: int,
) -> AnchorRow:
    if period not in decisions:
        raise ValueError(f"missing upstream-ranker decision for target period {period}")
    base = build_anchor_row(period, daily_by_period[period], history, actual_by_period.get(period), daily_sources[period])
    return add_upstream_features(base, decisions[period], top_limit)


def add_upstream_features(row: AnchorRow, decision: Decision, top_limit: int) -> AnchorRow:
    features = {number: {**row.features[number], **zero_upstream()} for number in number_range()}
    labels = {number: list(row.labels.get(number, ())) for number in number_range()}
    add_topk_features(features, labels, decision.payload.get("top_k") or [], top_limit)
    portfolio = decision.payload.get("portfolio") or {}
    add_portfolio_features(features, labels, portfolio.get("main") or [], "upstream_main_score", "upstream_main_freq", "upstream_main_nei_score", "upstream_main")
    add_portfolio_features(features, labels, portfolio.get("exploration") or [], "upstream_explore_score", "", "upstream_explore_nei_score", "upstream_explore")
    return AnchorRow(row.period, row.date, f"{row.source} | {decision.source}", features, labels, row.line_order, row.actual)


def zero_upstream() -> dict[str, float]:
    return {key: 0.0 for key in UPSTREAM_FEATURE_KEYS}


def add_topk_features(
    features: dict[int, dict[str, float]],
    labels: dict[int, list[str]],
    rows: Sequence[Mapping[str, Any]],
    top_limit: int,
) -> None:
    source_sets = {number: set() for number in number_range()}
    for rank, item in enumerate(rows[:top_limit], start=1):
        score = item_score(item) / math.log2(rank + 1)
        for number in ticket(item):
            add_upstream_anchor(features, labels, number, score, "upstream_top_score", "upstream_top_nei_score", f"upstream_top{rank}")
            features[number]["upstream_top_freq"] += 1.0
            features[number]["upstream_top_rank_decay"] += 1.0 / math.log2(rank + 1)
            source_sets[number].add(str(item.get("source_layer") or "unknown"))
    for number, sources in source_sets.items():
        features[number]["upstream_source_diversity"] = float(len(sources))


def add_portfolio_features(
    features: dict[int, dict[str, float]],
    labels: dict[int, list[str]],
    rows: Sequence[Mapping[str, Any]],
    exact_key: str,
    freq_key: str,
    neighbor_key: str,
    label: str,
) -> None:
    for index, item in enumerate(rows, start=1):
        score = item_score(item) / math.sqrt(index)
        for number in ticket(item):
            add_upstream_anchor(features, labels, number, score, exact_key, neighbor_key, f"{label}{index}")
            if freq_key:
                features[number][freq_key] += 1.0


def add_upstream_anchor(
    features: dict[int, dict[str, float]],
    labels: dict[int, list[str]],
    number: int,
    score: float,
    exact_key: str,
    neighbor_key: str,
    label: str,
) -> None:
    if inside(number):
        features[number][exact_key] += score
        labels[number].append(f"{label}:exact")
    for candidate in (number - 1, number + 1):
        if inside(candidate):
            features[candidate][neighbor_key] += score * 0.55
            labels[candidate].append(f"{label}:neighbor")


def ticket(item: Mapping[str, Any]) -> tuple[int, ...]:
    values = tuple(sorted(int(number) for number in item.get("ticket") or []))
    if len(values) != 5 or len(set(values)) != 5:
        raise ValueError(f"invalid upstream-ranker ticket: {item.get('ticket')}")
    return values


def item_score(item: Mapping[str, Any]) -> float:
    return float(item.get("verifier_score") or item.get("score") or 0.0) + 0.1


def evaluate_strategies(rows: Sequence[AnchorRow], ml_min_train: int) -> dict[str, Any]:
    output = {
        "anchor_first_static_spread": fixed_result(rows, lambda row, count: choose_by_weights(row, STATIC_WEIGHTS, count, SPREAD_DISTANCE)),
        "upstream_anchor_static": fixed_result(rows, lambda row, count: choose_by_weights(row, UPSTREAM_ONLY_WEIGHTS, count, SPREAD_DISTANCE)),
        "mainline_anchor_static": fixed_result(rows, lambda row, count: choose_by_weights(row, MAINLINE_STATIC_WEIGHTS, count, 0)),
        "mainline_anchor_static_spread": fixed_result(rows, lambda row, count: choose_by_weights(row, MAINLINE_STATIC_WEIGHTS, count, SPREAD_DISTANCE)),
    }
    output["mainline_anchor_logit"] = rolling_model_result(rows, ml_min_train, "logit", 0)
    output["mainline_anchor_logit_spread"] = rolling_model_result(rows, ml_min_train, "logit", SPREAD_DISTANCE)
    output["mainline_anchor_forest_spread"] = rolling_model_result(rows, ml_min_train, "forest", SPREAD_DISTANCE)
    output["mainline_blend_spread"] = rolling_blend_result(rows, ml_min_train)
    return output


def fixed_result(rows: Sequence[AnchorRow], chooser: Any) -> dict[str, Any]:
    return {f"top{count}": result_for(rows, chooser, count) for count in (2, 3)}


def result_for(rows: Sequence[AnchorRow], chooser: Any, count: int) -> dict[str, Any]:
    evaluated = [evaluate_anchor_choice(row, chooser(row, count)) for row in rows]
    return {"summary": summarize_with_lift(evaluated, count), "recent_rows": evaluated[-RECENT_WINDOW:]}


def rolling_model_result(rows: Sequence[AnchorRow], ml_min_train: int, model_kind: str, min_distance: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for count in (2, 3):
        evaluated = []
        for index, row in enumerate(rows):
            if index < ml_min_train:
                continue
            scores = model_scores(row, train_model(rows[:index], model_kind))
            evaluated.append(evaluate_anchor_choice(row, choose_by_scores(scores, count, min_distance)))
        output[f"top{count}"] = {"summary": summarize_with_lift(evaluated, count), "recent_rows": evaluated[-RECENT_WINDOW:]}
    return output


def rolling_blend_result(rows: Sequence[AnchorRow], ml_min_train: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for count in (2, 3):
        evaluated = []
        for index, row in enumerate(rows):
            if index < ml_min_train:
                continue
            scores = blend_scores(row, model_scores(row, train_model(rows[:index], "logit")))
            evaluated.append(evaluate_anchor_choice(row, choose_by_scores(scores, count, SPREAD_DISTANCE)))
        output[f"top{count}"] = {"summary": summarize_with_lift(evaluated, count), "recent_rows": evaluated[-RECENT_WINDOW:]}
    return output


def train_model(rows: Sequence[AnchorRow], model_kind: str) -> Any:
    x_rows, labels = training_matrix(rows)
    if model_kind == "forest":
        model = ExtraTreesClassifier(n_estimators=120, max_depth=5, class_weight="balanced", random_state=42)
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
        raise ValueError("anchor-objective training needs both positive and negative labels")
    return x_rows, labels


def model_scores(row: AnchorRow, model: Any) -> dict[int, float]:
    probabilities = model.predict_proba([feature_vector(row, number) for number in number_range()])
    return {number: float(probabilities[index][1]) for index, number in enumerate(number_range())}


def feature_vector(row: AnchorRow, number: int) -> list[float]:
    values = row.features[number]
    return [float(values.get(key, 0.0)) for key in MAINLINE_KEYS]


def blend_scores(row: AnchorRow, ml_scores: Mapping[int, float]) -> dict[int, float]:
    static = normalized(weight_scores(row, MAINLINE_STATIC_WEIGHTS))
    upstream = normalized(weight_scores(row, UPSTREAM_ONLY_WEIGHTS))
    ml = normalized(ml_scores)
    return {
        number: 0.5 * ml[number] + 0.3 * static[number] + 0.2 * upstream[number]
        for number in number_range()
    }


def choose_by_weights(row: AnchorRow, weights: Mapping[str, float], count: int, min_distance: int) -> list[int]:
    return choose_by_scores(weight_scores(row, weights), count, min_distance)


def weight_scores(row: AnchorRow, weights: Mapping[str, float]) -> dict[int, float]:
    return {
        number: sum(float(weights.get(key, 0.0)) * float(row.features[number].get(key, 0.0)) for key in MAINLINE_KEYS)
        for number in number_range()
    }


def normalized(scores: Mapping[int, float]) -> dict[int, float]:
    values = list(scores.values())
    low, high = min(values), max(values)
    if high == low:
        return {number: 0.0 for number in scores}
    return {number: (float(value) - low) / (high - low) for number, value in scores.items()}


def choose_by_scores(scores: Mapping[int, float], count: int, min_distance: int) -> list[int]:
    chosen: list[int] = []
    for number, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
        if min_distance and any(abs(number - existing) < min_distance for existing in chosen):
            continue
        chosen.append(number)
        if len(chosen) == count:
            return chosen
    raise ValueError(f"cannot choose {count} anchors")


def summarize_with_lift(rows: Sequence[Mapping[str, Any]], count: int) -> dict[str, Any]:
    anchor_hits = [int(row["anchor_hits"]) for row in rows]
    band_hits = [int(row["band_hits"]) for row in rows]
    expected_anchor = [random_anchor_expected(frozenset(row["actual"]), count) for row in rows]
    expected_band = [random_band_expected(frozenset(row["actual"]), count) for row in rows]
    return {
        "periods": len(rows),
        "avg_anchor_hits": avg(anchor_hits),
        "recent_avg_anchor_hits": avg(anchor_hits[-RECENT_WINDOW:]),
        "short_avg_anchor_hits": avg(anchor_hits[-SHORT_WINDOW:]),
        "avg_band_hits": avg(band_hits),
        "recent_avg_band_hits": avg(band_hits[-RECENT_WINDOW:]),
        "expected_anchor_hits": round(statistics.mean(expected_anchor), 4) if expected_anchor else 0.0,
        "expected_band_hits": round(statistics.mean(expected_band), 4) if expected_band else 0.0,
        "avg_anchor_lift": round(avg(anchor_hits) - avg_float(expected_anchor), 4),
        "avg_band_lift": round(avg(band_hits) - avg_float(expected_band), 4),
        "zero_anchor": sum(value == 0 for value in anchor_hits),
        "all_anchor_success": sum(value >= count for value in anchor_hits),
        "last6_anchor_hits": anchor_hits[-SHORT_WINDOW:],
        "last6_band_hits": band_hits[-SHORT_WINDOW:],
    }


def current_results(
    rows: Sequence[AnchorRow],
    current: AnchorRow,
    strategies: Mapping[str, Any],
    ml_min_train: int,
) -> dict[str, Any]:
    choices = {
        "anchor_first_static_spread": lambda count: choose_by_weights(current, STATIC_WEIGHTS, count, SPREAD_DISTANCE),
        "upstream_anchor_static": lambda count: choose_by_weights(current, UPSTREAM_ONLY_WEIGHTS, count, SPREAD_DISTANCE),
        "mainline_anchor_static": lambda count: choose_by_weights(current, MAINLINE_STATIC_WEIGHTS, count, 0),
        "mainline_anchor_static_spread": lambda count: choose_by_weights(current, MAINLINE_STATIC_WEIGHTS, count, SPREAD_DISTANCE),
        "mainline_anchor_logit_spread": lambda count: choose_by_scores(model_scores(current, train_model(rows, "logit")), count, SPREAD_DISTANCE),
        "mainline_anchor_forest_spread": lambda count: choose_by_scores(model_scores(current, train_model(rows, "forest")), count, SPREAD_DISTANCE),
        "mainline_blend_spread": lambda count: choose_by_scores(blend_scores(current, model_scores(current, train_model(rows, "logit"))), count, SPREAD_DISTANCE),
    }
    return {
        "target_period": current.period,
        "target_date": current.date,
        "source": current.source,
        "strategies": {name: current_strategy_view(current, chooser) for name, chooser in choices.items()},
        "best_top2_strategy": best_strategy_name(strategies, "top2"),
        "best_top3_strategy": best_strategy_name(strategies, "top3"),
        "ml_min_train": ml_min_train,
    }


def current_strategy_view(row: AnchorRow, chooser: Any) -> dict[str, Any]:
    return {f"top{count}": current_anchor_view(row, chooser(count)) for count in (2, 3)}


def current_anchor_view(row: AnchorRow, anchors: Sequence[int]) -> dict[str, Any]:
    band = sorted({number for anchor in anchors for number in anchor_band(anchor)})
    return {
        "anchors": list(anchors),
        "band": band,
        "copy_text": copy_text(anchors),
        "band_copy_text": copy_text(band),
        "anchor_details": [
            {"number": number, "band": anchor_band(number), "labels": list(row.labels.get(number, ()))[:8]}
            for number in anchors
        ],
    }


def best_strategy_name(strategies: Mapping[str, Any], key: str) -> str:
    return ranking(strategies, key)[0]["name"]


def ranking(strategies: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    rows = [{"name": name, **result[key]["summary"]} for name, result in strategies.items() if result[key]["summary"]["periods"]]
    return sorted(rows, key=ranking_key, reverse=True)


def ranking_key(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    passes_random = float(row["avg_anchor_lift"]) > 0 and float(row["avg_band_lift"]) >= 0
    return (1.0 if passes_random else 0.0, float(row["avg_anchor_lift"]), float(row["avg_band_lift"]), float(row["recent_avg_anchor_hits"]))


def payload(
    config: Config,
    predict_rows: Sequence[Mapping[str, Any]],
    rows: Sequence[AnchorRow],
    current: AnchorRow,
    strategies: Mapping[str, Any],
    current_view: Mapping[str, Any],
    started: float,
) -> dict[str, Any]:
    return {
        "component": REPORT_BASENAME,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - started, 3),
        "architecture": architecture_notes(),
        "data_scope": data_scope(config, predict_rows, rows, current),
        "strategies": strategies,
        "recommendation": recommendation(strategies, current_view),
        "current": current_view,
    }


def architecture_notes() -> dict[str, str]:
    return {
        "goal": "make upstream top-k, daily lines, history, model, and selector all optimize anchor +/-1 hits",
        "label": "per-number positive label is actual contains n-1/n/n+1",
        "selector": "rank anchor centers, then greedily spread centers before expanding bands",
    }


def data_scope(config: Config, predict_rows: Sequence[Mapping[str, Any]], rows: Sequence[AnchorRow], current: AnchorRow) -> dict[str, Any]:
    actual_rows = [row for row in predict_rows if row.get("numbers")]
    latest = actual_rows[-1] if actual_rows else {}
    return {
        "latest_settled_period": str(latest.get("period") or ""),
        "latest_settled_date": latest.get("date") or "",
        "evaluation_periods": len(rows),
        "evaluation_range": [rows[0].period, rows[-1].period],
        "current_target_period": current.period,
        "current_target_date": current.date,
        "top_limit": config.top_limit,
        "ml_min_train": config.ml_min_train,
        "latest_upstream_decision": str(config.latest_upstream_decision),
    }


def recommendation(strategies: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, Any]:
    top2 = best_strategy_name(strategies, "top2")
    top3 = best_strategy_name(strategies, "top3")
    return {
        "primary": "anchor-objective-mainline",
        "best_top2_strategy": top2,
        "best_top2_current": current["strategies"][top2]["top2"],
        "best_top3_strategy": top3,
        "best_top3_current": current["strategies"][top3]["top3"],
        "ranking_top2": ranking(strategies, "top2")[:8],
        "ranking_top3": ranking(strategies, "top3")[:8],
    }


def write_outputs(output_dir: Path, data: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{REPORT_BASENAME}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / f"{REPORT_BASENAME}.md").write_text(render_markdown(data), encoding="utf-8")


def render_markdown(data: Mapping[str, Any]) -> str:
    lines = ["# Anchor Objective Mainline", ""]
    lines.extend(scope_lines(data))
    lines.extend(recommendation_lines(data["recommendation"]))
    lines.extend(ranking_lines("Top2", data["recommendation"]["ranking_top2"]))
    lines.extend(ranking_lines("Top3", data["recommendation"]["ranking_top3"]))
    return "\n".join(lines).rstrip() + "\n"


def scope_lines(data: Mapping[str, Any]) -> list[str]:
    scope = data["data_scope"]
    return [
        "## Scope",
        "",
        f"- latest_settled: `{scope['latest_settled_period']}` `{scope['latest_settled_date']}`",
        f"- evaluation: `{scope['evaluation_range'][0]} - {scope['evaluation_range'][1]}` `{scope['evaluation_periods']}` periods",
        f"- current_target: `{scope['current_target_period']}` `{scope['current_target_date']}`",
        f"- runtime_seconds: `{data['runtime_seconds']}`",
        f"- goal: {data['architecture']['goal']}",
    ]


def recommendation_lines(recommendation_data: Mapping[str, Any]) -> list[str]:
    top2 = recommendation_data["best_top2_current"]
    top3 = recommendation_data["best_top3_current"]
    return [
        "",
        "## Recommendation",
        "",
        f"- top2: `{recommendation_data['best_top2_strategy']}` anchors `{top2['copy_text']}` band `{top2['band_copy_text']}`",
        f"- top3: `{recommendation_data['best_top3_strategy']}` anchors `{top3['copy_text']}` band `{top3['band_copy_text']}`",
    ]


def ranking_lines(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["", f"## {title} Ranking", ""]
    lines.append("| rank | strategy | periods | anchor lift | band lift | avg anchor | recent | zero | last6 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for index, row in enumerate(rows, start=1):
        lines.append(
            f"| {index} | {row['name']} | {row['periods']} | {row['avg_anchor_lift']:.3f} | "
            f"{row['avg_band_lift']:.3f} | {row['avg_anchor_hits']:.3f} | {row['recent_avg_anchor_hits']:.3f} | "
            f"{row['zero_anchor']} | `{row['last6_anchor_hits']}` |"
        )
    return lines


def avg(values: Sequence[int]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def avg_float(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
