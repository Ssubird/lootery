"""Anchor-first experiment runner."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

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
    select_settled_periods,
)

ROOT = Path(__file__).resolve().parents[3]
REPORT_BASENAME = "anchor_first_lab"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / REPORT_BASENAME
RECENT_WINDOW = 12
SHORT_WINDOW = 6
ML_MIN_TRAIN = 10
SPREAD_DISTANCE = 4

STATIC_WEIGHTS = {
    "fusion_pick_exact": 3.2,
    "fusion_pick_nei": 1.6,
    "fusion_pool_exact": 1.0,
    "fusion_pool_nei": 0.6,
    "mingpan_pick_exact": 2.8,
    "mingpan_pick_nei": 1.2,
    "mingpan_pool_exact": 0.8,
    "mingpan_pool_nei": 0.5,
    "data_pick_exact": 1.6,
    "data_pick_nei": 0.8,
    "data_pool_exact": 0.4,
    "data_pool_nei": 0.3,
    "residual_pick_exact": 1.8,
    "residual_pick_nei": 1.2,
    "residual_pool_exact": 0.7,
    "residual_pool_nei": 0.5,
    "line_agree_exact": 0.7,
    "line_agree_nei": 0.4,
    "prev_exact": -0.25,
    "prev_band": 1.25,
    "freq_exact_5": -0.18,
    "freq_exact_10": -0.08,
    "freq_band_5": 0.35,
    "freq_band_10": 0.18,
    "freq_band_20": -0.05,
    "cold50": 0.3,
    "band_cold50": 0.25,
    "cold50_top5": 1.1,
    "band_gap": 0.55,
    "zone_low": 0.05,
    "zone_mid": 0.0,
    "zone_high": 0.08,
}

FUSION_COLD_WEIGHTS = {
    **{key: 0.0 for key in FEATURE_KEYS},
    "fusion_pick_exact": 3.6,
    "fusion_pick_nei": 1.9,
    "fusion_pool_exact": 1.3,
    "fusion_pool_nei": 0.8,
    "line_agree_exact": 0.5,
    "line_agree_nei": 0.35,
    "prev_band": 0.8,
    "cold50_top5": 1.4,
    "band_gap": 0.6,
}

HISTORY_WEIGHTS = {
    **{key: 0.0 for key in FEATURE_KEYS},
    "prev_band": 2.3,
    "prev_exact": -0.5,
    "freq_band_5": 0.85,
    "freq_band_10": 0.25,
    "freq_band_20": -0.12,
    "cold50_top5": 1.0,
    "band_gap": 0.85,
    "band_cold50": 0.45,
}


@dataclass(frozen=True)
class Config:
    predict_path: Path
    archive_root: Path
    latest_daily: Path
    output_dir: Path
    target_count: int
    ml_min_train: int


Strategy = Callable[[AnchorRow, int], list[int]]


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    payload = run(config)
    write_outputs(config.output_dir, payload)
    print(json.dumps(payload["recommendation"], ensure_ascii=False, indent=2))
    print(f"[OK] wrote {config.output_dir / (REPORT_BASENAME + '.json')}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="Anchor-first lab")
    parser.add_argument("--predict", type=Path, default=ROOT / "data" / "predict" / "keno8_predict_data.json")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "reports" / "archive")
    parser.add_argument("--latest-daily", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-count", type=int, default=0)
    parser.add_argument("--ml-min-train", type=int, default=ML_MIN_TRAIN)
    args = parser.parse_args(argv)
    return Config(args.predict, args.archive_root, args.latest_daily, args.output_dir, int(args.target_count), int(args.ml_min_train))


def run(config: Config) -> dict[str, Any]:
    started = time.time()
    predict_rows = read_json(config.predict_path)
    history = actual_history(predict_rows)
    actual_by_period = {period: set(numbers) for period, numbers, _ in history}
    daily_by_period, daily_sources = load_daily_reports(config.archive_root, config.latest_daily)
    settled_periods = select_settled_periods(daily_by_period, actual_by_period, config.target_count)
    current_period = latest_daily_period(config.latest_daily, daily_by_period)
    settled_rows = [row_for(period, daily_by_period, daily_sources, history, actual_by_period) for period in settled_periods]
    current_row = row_for(current_period, daily_by_period, daily_sources, history, actual_by_period)
    return build_payload(config, predict_rows, settled_rows, current_row, started)


def row_for(
    period: str,
    daily_by_period: Mapping[str, Any],
    daily_sources: Mapping[str, str],
    history: Sequence[tuple[str, frozenset[int], str]],
    actual_by_period: Mapping[str, set[int]],
) -> AnchorRow:
    return build_anchor_row(period, daily_by_period[period], history, actual_by_period.get(period), daily_sources[period])


def build_payload(
    config: Config,
    predict_rows: Sequence[Mapping[str, Any]],
    settled_rows: Sequence[AnchorRow],
    current_row: AnchorRow,
    started: float,
) -> dict[str, Any]:
    strategies = evaluate_strategies(settled_rows, config.ml_min_train)
    baseline = random_baseline(settled_rows)
    current = current_recommendations(settled_rows, current_row, strategies, config.ml_min_train)
    return {
        "component": REPORT_BASENAME,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_seconds": round(time.time() - started, 3),
        "architecture": architecture_notes(),
        "data_scope": data_scope(config, predict_rows, settled_rows, current_row),
        "random_baseline": baseline,
        "strategies": strategies,
        "recommendation": recommendation(strategies, current, baseline),
        "current": current,
    }


def architecture_notes() -> dict[str, str]:
    return {
        "goal": "predict anchor centers first; tickets are a downstream use of the anchor band",
        "anchor_definition": "anchor n is successful when actual contains n-1, n, or n+1",
        "primary_metric": "avg_anchor_hits counts successful selected centers, not exact ticket hits",
        "band_metric": "avg_band_hits counts actual numbers captured by the union of selected anchor bands",
    }


def data_scope(
    config: Config,
    predict_rows: Sequence[Mapping[str, Any]],
    settled_rows: Sequence[AnchorRow],
    current_row: AnchorRow,
) -> dict[str, Any]:
    actual_rows = [row for row in predict_rows if row.get("numbers")]
    latest = actual_rows[-1] if actual_rows else {}
    return {
        "predict_path": str(config.predict_path),
        "archive_root": str(config.archive_root),
        "latest_daily": str(config.latest_daily),
        "latest_settled_period": str(latest.get("period") or ""),
        "latest_settled_date": latest.get("date") or "",
        "evaluation_periods": len(settled_rows),
        "evaluation_range": [settled_rows[0].period, settled_rows[-1].period],
        "current_target_period": current_row.period,
        "current_target_date": current_row.date,
        "ml_min_train": config.ml_min_train,
    }


def evaluate_strategies(rows: Sequence[AnchorRow], ml_min_train: int) -> dict[str, Any]:
    fixed = fixed_strategies()
    output = {name: evaluate_fixed_strategy(rows, chooser) for name, chooser in fixed.items()}
    output["ml_anchor"] = evaluate_ml_strategy(rows, ml_min_train, 0)
    output["ml_anchor_spread"] = evaluate_ml_strategy(rows, ml_min_train, SPREAD_DISTANCE)
    return output


def fixed_strategies() -> dict[str, Strategy]:
    return {
        "fusion_pick": lambda row, count: choose_from_order(row, "fusion_pick", count),
        "fusion_pool": lambda row, count: choose_from_order(row, "fusion_pool", count),
        "line_static": lambda row, count: choose_by_weights(row, STATIC_WEIGHTS, count, 0),
        "line_static_spread": lambda row, count: choose_by_weights(row, STATIC_WEIGHTS, count, SPREAD_DISTANCE),
        "fusion_cold": lambda row, count: choose_by_weights(row, FUSION_COLD_WEIGHTS, count, 0),
        "history_anchor": lambda row, count: choose_by_weights(row, HISTORY_WEIGHTS, count, SPREAD_DISTANCE),
        "expert_vote": lambda row, count: choose_expert_vote(row, count),
    }


def evaluate_fixed_strategy(rows: Sequence[AnchorRow], chooser: Strategy) -> dict[str, Any]:
    return {f"top{count}": strategy_result(rows, chooser, count) for count in (2, 3)}


def strategy_result(rows: Sequence[AnchorRow], chooser: Strategy, count: int) -> dict[str, Any]:
    evaluated = [evaluate_anchor_choice(row, chooser(row, count)) for row in rows]
    return {"summary": summarize(evaluated, count), "recent_rows": evaluated[-RECENT_WINDOW:]}


def evaluate_ml_strategy(rows: Sequence[AnchorRow], ml_min_train: int, min_distance: int) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for count in (2, 3):
        evaluated = []
        for index, row in enumerate(rows):
            if index < ml_min_train:
                continue
            scores = ml_scores(row, train_model(rows[:index]))
            evaluated.append(evaluate_anchor_choice(row, choose_by_scores(scores, count, min_distance)))
        output[f"top{count}"] = {"summary": summarize(evaluated, count), "recent_rows": evaluated[-RECENT_WINDOW:]}
    return output


def choose_from_order(row: AnchorRow, key: str, count: int) -> list[int]:
    values = [number for number in row.line_order.get(key, ()) if inside(number)]
    if len(values) < count:
        raise ValueError(f"{row.period} {key} has only {len(values)} values; need {count}")
    return values[:count]


def choose_by_weights(row: AnchorRow, weights: Mapping[str, float], count: int, min_distance: int) -> list[int]:
    scores = {
        number: sum(float(weights.get(key, 0.0)) * float(row.features[number].get(key, 0.0)) for key in FEATURE_KEYS)
        for number in number_range()
    }
    return choose_by_scores(scores, count, min_distance)


def choose_by_scores(scores: Mapping[int, float], count: int, min_distance: int) -> list[int]:
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    chosen: list[int] = []
    for number, _ in ranked:
        if min_distance and any(abs(number - existing) < min_distance for existing in chosen):
            continue
        chosen.append(number)
        if len(chosen) == count:
            return chosen
    raise ValueError(f"cannot choose {count} anchors with min_distance={min_distance}")


def choose_expert_vote(row: AnchorRow, count: int) -> list[int]:
    votes: dict[int, float] = {}
    add_votes(votes, choose_from_order(row, "fusion_pick", min(3, count + 1)), 2.0)
    add_votes(votes, choose_by_weights(row, STATIC_WEIGHTS, min(4, count + 2), 0), 1.4)
    add_votes(votes, choose_by_weights(row, HISTORY_WEIGHTS, min(4, count + 2), SPREAD_DISTANCE), 1.0)
    add_votes(votes, choose_by_weights(row, FUSION_COLD_WEIGHTS, min(4, count + 2), 0), 1.2)
    return choose_by_scores(votes, count, 0)


def add_votes(votes: dict[int, float], values: Sequence[int], base_weight: float) -> None:
    for index, number in enumerate(values, start=1):
        votes[int(number)] = votes.get(int(number), 0.0) + base_weight / math.log2(index + 1)


def train_model(rows: Sequence[AnchorRow]) -> Any:
    x_rows, labels = training_matrix(rows)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=800, C=0.75, class_weight="balanced", random_state=42))
    model.fit(x_rows, labels)
    return model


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
        raise ValueError("ML anchor training requires both positive and negative labels")
    return x_rows, labels


def ml_scores(row: AnchorRow, model: Any) -> dict[int, float]:
    probabilities = model.predict_proba([feature_vector(row, number) for number in number_range()])
    return {number: float(probabilities[index][1]) for index, number in enumerate(number_range())}


def feature_vector(row: AnchorRow, number: int) -> list[float]:
    values = row.features[number]
    return [float(values.get(key, 0.0)) for key in FEATURE_KEYS]


def evaluate_anchor_choice(row: AnchorRow, anchors: Sequence[int]) -> dict[str, Any]:
    if row.actual is None:
        raise ValueError(f"cannot evaluate unsettled period {row.period}")
    details = [anchor_detail(row, anchor) for anchor in anchors]
    band = sorted({number for anchor in anchors for number in anchor_band(anchor)})
    band_hits = sorted(set(band) & set(row.actual))
    return {
        "period": row.period,
        "date": row.date,
        "actual": sorted(row.actual),
        "anchors": details,
        "anchor_hits": sum(1 for item in details if item["anchor_hit"]),
        "exact_hits": sum(1 for item in details if item["exact_hit"]),
        "band": band,
        "band_hits": len(band_hits),
        "band_hit_numbers": band_hits,
        "copy_text": copy_text(anchors),
        "band_copy_text": copy_text(band),
    }


def anchor_detail(row: AnchorRow, anchor: int) -> dict[str, Any]:
    actual = row.actual or frozenset()
    band = anchor_band(anchor)
    hits = sorted(set(band) & set(actual))
    return {
        "number": int(anchor),
        "band": band,
        "anchor_hit": bool(hits),
        "exact_hit": int(anchor) in actual,
        "hit_numbers": hits,
        "labels": list(row.labels.get(int(anchor), ()))[:8],
    }


def summarize(rows: Sequence[Mapping[str, Any]], count: int) -> dict[str, Any]:
    anchor_hits = [int(row["anchor_hits"]) for row in rows]
    exact_hits = [int(row["exact_hits"]) for row in rows]
    band_hits = [int(row["band_hits"]) for row in rows]
    return {
        "periods": len(rows),
        "avg_anchor_hits": avg(anchor_hits),
        "recent_avg_anchor_hits": avg(anchor_hits[-RECENT_WINDOW:]),
        "short_avg_anchor_hits": avg(anchor_hits[-SHORT_WINDOW:]),
        "anchor_success_rate": round(sum(anchor_hits) / (len(rows) * count), 4) if rows else 0.0,
        "any_anchor_success": sum(value >= 1 for value in anchor_hits),
        "all_anchor_success": sum(value >= count for value in anchor_hits),
        "zero_anchor": sum(value == 0 for value in anchor_hits),
        "avg_exact_hits": avg(exact_hits),
        "avg_band_hits": avg(band_hits),
        "recent_avg_band_hits": avg(band_hits[-RECENT_WINDOW:]),
        "last6_anchor_hits": anchor_hits[-SHORT_WINDOW:],
        "last6_band_hits": band_hits[-SHORT_WINDOW:],
    }


def random_baseline(rows: Sequence[AnchorRow]) -> dict[str, Any]:
    return {f"top{count}": random_for_count(rows, count) for count in (2, 3)}


def random_for_count(rows: Sequence[AnchorRow], count: int) -> dict[str, float]:
    anchor_values = [random_anchor_expected(row.actual, count) for row in rows if row.actual is not None]
    band_values = [random_band_expected(row.actual, count) for row in rows if row.actual is not None]
    return {
        "expected_avg_anchor_hits": round(statistics.mean(anchor_values), 4),
        "expected_avg_band_hits": round(statistics.mean(band_values), 4),
    }


def random_anchor_expected(actual: frozenset[int], count: int) -> float:
    successful = sum(1 for number in number_range() if anchor_success(number, actual))
    return count * successful / float(NUMBER_MAX)


def random_band_expected(actual: frozenset[int], count: int) -> float:
    denominator = comb(NUMBER_MAX, count)
    total = 0.0
    for number in actual:
        covering = len([anchor for anchor in anchor_band(number) if inside(anchor)])
        total += 1.0 - comb(NUMBER_MAX - covering, count) / denominator
    return total


def current_recommendations(
    rows: Sequence[AnchorRow],
    current: AnchorRow,
    strategies: Mapping[str, Any],
    ml_min_train: int,
) -> dict[str, Any]:
    output = {"target_period": current.period, "target_date": current.date, "source": current.source, "strategies": current_fixed_strategies(current)}
    output["strategies"]["ml_anchor"] = current_ml(current, rows, ml_min_train, 0)
    output["strategies"]["ml_anchor_spread"] = current_ml(current, rows, ml_min_train, SPREAD_DISTANCE)
    output["best_top2_strategy"] = best_strategy_name(strategies, "top2")
    output["best_top3_strategy"] = best_strategy_name(strategies, "top3")
    return output


def current_fixed_strategies(current: AnchorRow) -> dict[str, Any]:
    return {name: current_strategy_view(current, lambda count, chooser=chooser: chooser(current, count)) for name, chooser in fixed_strategies().items()}


def current_ml(current: AnchorRow, rows: Sequence[AnchorRow], ml_min_train: int, min_distance: int) -> dict[str, Any]:
    if len(rows) < ml_min_train:
        raise ValueError(f"ML current recommendation needs at least {ml_min_train} settled rows")
    scores = ml_scores(current, train_model(rows))
    return current_strategy_view(current, lambda count: choose_by_scores(scores, count, min_distance))


def current_strategy_view(row: AnchorRow, chooser: Callable[[int], Sequence[int]]) -> dict[str, Any]:
    return {f"top{count}": current_anchor_view(row, chooser(count)) for count in (2, 3)}


def current_anchor_view(row: AnchorRow, anchors: Sequence[int]) -> dict[str, Any]:
    band = sorted({number for anchor in anchors for number in anchor_band(anchor)})
    view = {"anchors": list(anchors), "band": band, "copy_text": copy_text(anchors), "band_copy_text": copy_text(band), "anchor_details": anchor_details(row, anchors)}
    if row.actual is not None:
        view["outcome"] = evaluate_anchor_choice(row, anchors)
    return view


def anchor_details(row: AnchorRow, anchors: Sequence[int]) -> list[dict[str, Any]]:
    return [
        {
            "number": int(anchor),
            "band": anchor_band(anchor),
            "line_agree_exact": round(float(row.features[int(anchor)].get("line_agree_exact", 0.0)), 4),
            "labels": list(row.labels.get(int(anchor), ()))[:8],
        }
        for anchor in anchors
    ]


def recommendation(
    strategies: Mapping[str, Any],
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    top2_ranking = strategy_ranking(strategies, "top2", baseline)
    top3_ranking = strategy_ranking(strategies, "top3", baseline)
    top2 = str(top2_ranking[0]["name"])
    top3 = str(top3_ranking[0]["name"])
    return {
        "primary": "anchor-first",
        "best_top2_strategy": top2,
        "best_top2_current": current["strategies"][top2]["top2"],
        "best_top3_strategy": top3,
        "best_top3_current": current["strategies"][top3]["top3"],
        "strategy_ranking_top2": top2_ranking[:6],
        "strategy_ranking_top3": top3_ranking[:6],
    }


def best_strategy_name(strategies: Mapping[str, Any], key: str) -> str:
    return strategy_ranking(strategies, key, {})[0]["name"]


def strategy_ranking(
    strategies: Mapping[str, Any],
    key: str,
    baseline: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    random_row = baseline.get(key) or {}
    for name, result in strategies.items():
        summary = result[key]["summary"]
        if summary["periods"]:
            rows.append(with_lift(name, summary, random_row))
    return sorted(rows, key=ranking_key, reverse=True)


def with_lift(
    name: str,
    summary: Mapping[str, Any],
    random_row: Mapping[str, Any],
) -> dict[str, Any]:
    anchor_base = float(random_row.get("expected_avg_anchor_hits") or 0.0)
    band_base = float(random_row.get("expected_avg_band_hits") or 0.0)
    return {
        "name": name,
        **summary,
        "avg_anchor_lift": round(float(summary["avg_anchor_hits"]) - anchor_base, 4),
        "avg_band_lift": round(float(summary["avg_band_hits"]) - band_base, 4),
    }


def ranking_key(row: Mapping[str, Any]) -> tuple[float, float, float, float, float]:
    passes_random = float(row["avg_anchor_lift"]) > 0 and float(row["avg_band_lift"]) >= 0
    return (
        1.0 if passes_random else 0.0,
        float(row["avg_anchor_lift"]),
        float(row["avg_band_lift"]),
        float(row["avg_anchor_hits"]),
        float(row["recent_avg_anchor_hits"]),
    )


def write_outputs(output_dir: Path, payload: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{REPORT_BASENAME}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / f"{REPORT_BASENAME}.md").write_text(render_markdown(payload), encoding="utf-8")


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Anchor First Lab", ""]
    lines.extend(scope_lines(payload))
    lines.extend(recommendation_lines(payload["recommendation"]))
    lines.extend(ranking_lines("Top2", payload["recommendation"]["strategy_ranking_top2"]))
    lines.extend(ranking_lines("Top3", payload["recommendation"]["strategy_ranking_top3"]))
    lines.extend(current_lines(payload["current"], payload["recommendation"]))
    return "\n".join(lines).rstrip() + "\n"


def scope_lines(payload: Mapping[str, Any]) -> list[str]:
    scope = payload["data_scope"]
    return [
        "## Scope",
        "",
        f"- latest_settled: `{scope['latest_settled_period']}` `{scope['latest_settled_date']}`",
        f"- evaluation: `{scope['evaluation_range'][0]} - {scope['evaluation_range'][1]}` `{scope['evaluation_periods']}` periods",
        f"- current_target: `{scope['current_target_period']}` `{scope['current_target_date']}`",
        f"- runtime_seconds: `{payload['runtime_seconds']}`",
        f"- definition: {payload['architecture']['anchor_definition']}",
    ]


def recommendation_lines(recommendation_data: Mapping[str, Any]) -> list[str]:
    top2 = recommendation_data["best_top2_current"]
    top3 = recommendation_data["best_top3_current"]
    return [
        "",
        "## Recommendation",
        "",
        f"- best_top2_strategy: `{recommendation_data['best_top2_strategy']}` anchors `{top2['copy_text']}` band `{top2['band_copy_text']}`",
        f"- best_top3_strategy: `{recommendation_data['best_top3_strategy']}` anchors `{top3['copy_text']}` band `{top3['band_copy_text']}`",
    ]


def ranking_lines(title: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["", f"## {title} Ranking", ""]
    lines.append("| rank | strategy | periods | anchor lift | band lift | avg anchor | recent | zero | last6 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for index, row in enumerate(rows, start=1):
        lines.append(
            f"| {index} | {row['name']} | {row['periods']} | {row['avg_anchor_lift']:.3f} | "
            f"{row['avg_band_lift']:.3f} | {row['avg_anchor_hits']:.3f} | "
            f"{row['recent_avg_anchor_hits']:.3f} | {row['zero_anchor']} | `{row['last6_anchor_hits']}` |"
        )
    return lines


def current_lines(current: Mapping[str, Any], recommendation_data: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Current", ""]
    for key in ("best_top2_strategy", "best_top3_strategy"):
        strategy = str(recommendation_data[key])
        view_key = "top2" if key == "best_top2_strategy" else "top3"
        view = current["strategies"][strategy][view_key]
        lines.append(f"- `{strategy}` `{view_key}` anchors `{view['copy_text']}` band `{view['band_copy_text']}`")
    return lines


def avg(values: Sequence[int]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
