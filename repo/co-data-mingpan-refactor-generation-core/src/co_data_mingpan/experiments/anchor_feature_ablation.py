"""Walk-forward feature-group ablation for the focused-anchor model."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from co_data_mingpan.anchor_pipeline.anchor_features import AnchorRow, anchor_success, number_range
from co_data_mingpan.anchor_pipeline.anchor_first_lab import evaluate_anchor_choice
from co_data_mingpan.anchor_pipeline.focused_anchor_model import (
    FOCUSED_FEATURE_KEYS,
    SPREAD_DISTANCE,
    choose_by_scores,
    summarize_with_lift,
)

MIN_TRAIN = 10
HOLDOUT_SIZE = 12
ANCHOR_COUNT = 2
COLD_KEYS = frozenset({"cold50", "band_cold50", "cold50_top5", "band_gap"})
HISTORY_KEYS = frozenset(
    key for key in FOCUSED_FEATURE_KEYS if key.startswith(("prev_", "freq_", "cold", "band_", "zone_"))
)
LINE_KEYS = frozenset(
    key for key in FOCUSED_FEATURE_KEYS if key.startswith(("fusion_", "residual_", "mingpan_", "data_", "line_agree_"))
)


def feature_sets() -> dict[str, tuple[str, ...]]:
    full = tuple(FOCUSED_FEATURE_KEYS)
    return {
        "full": full,
        "no_source_anchor": without_prefix(full, "source_anchor_"),
        "no_upstream": without_prefix(full, "upstream_"),
        "no_history": tuple(key for key in full if key not in HISTORY_KEYS),
        "no_cold": tuple(key for key in full if key not in COLD_KEYS),
        "line_only": tuple(key for key in full if key in LINE_KEYS),
        "line_plus_cold": tuple(key for key in full if key in LINE_KEYS or key in COLD_KEYS),
    }


def without_prefix(keys: Sequence[str], prefix: str) -> tuple[str, ...]:
    return tuple(key for key in keys if not key.startswith(prefix))


def run(rows: Sequence[AnchorRow]) -> dict[str, Any]:
    variants = [evaluate(rows, name, keys) for name, keys in feature_sets().items()]
    baseline = next(row for row in variants if row["name"] == "full")
    selected = max(variants, key=dev_rank)
    return {
        "settled_periods": len(rows),
        "rolling_periods": len(rows) - MIN_TRAIN,
        "baseline": baseline,
        "variants": variants,
        "selected_on_dev": selected["name"],
        "verdict": verdict(baseline, selected),
    }


def evaluate(rows: Sequence[AnchorRow], name: str, keys: Sequence[str]) -> dict[str, Any]:
    evaluated: list[dict[str, Any]] = []
    for index in range(MIN_TRAIN, len(rows)):
        model = train(rows[:index], keys)
        scores = predict_scores(rows[index], model, keys)
        anchors = choose_by_scores(scores, ANCHOR_COUNT, SPREAD_DISTANCE)
        evaluated.append(evaluate_anchor_choice(rows[index], anchors))
    return {
        "name": name,
        "feature_count": len(keys),
        "all": summarize_with_lift(evaluated, ANCHOR_COUNT),
        "dev": summarize_with_lift(evaluated[:-HOLDOUT_SIZE], ANCHOR_COUNT),
        "held_out": summarize_with_lift(evaluated[-HOLDOUT_SIZE:], ANCHOR_COUNT),
        "last6": compact_rows(evaluated[-6:]),
    }


def train(rows: Sequence[AnchorRow], keys: Sequence[str]) -> Any:
    x_rows: list[list[float]] = []
    labels: list[int] = []
    for row in rows:
        if row.actual is None:
            continue
        for number in number_range():
            x_rows.append(vector(row, number, keys))
            labels.append(1 if anchor_success(number, row.actual) else 0)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=800, C=0.75, class_weight="balanced", random_state=42),
    )
    return model.fit(x_rows, labels)


def predict_scores(row: AnchorRow, model: Any, keys: Sequence[str]) -> dict[int, float]:
    probabilities = model.predict_proba([vector(row, number, keys) for number in number_range()])
    return {number: float(probabilities[index][1]) for index, number in enumerate(number_range())}


def vector(row: AnchorRow, number: int, keys: Sequence[str]) -> list[float]:
    return [float(row.features[number].get(key, 0.0)) for key in keys]


def compact_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "period": row["period"],
            "anchors": [item["number"] for item in row["anchors"]],
            "anchor_hits": row["anchor_hits"],
            "band_hits": row["band_hits"],
        }
        for row in rows
    ]


def dev_rank(row: Mapping[str, Any]) -> tuple[float, float, int]:
    dev = row["dev"]
    return float(dev["avg_anchor_hits"]), float(dev["avg_band_hits"]), -int(row["feature_count"])


def verdict(baseline: Mapping[str, Any], selected: Mapping[str, Any]) -> str:
    if selected["name"] == "full":
        return "keep_full"
    base = baseline["held_out"]
    candidate = selected["held_out"]
    improved = (
        float(candidate["avg_anchor_hits"]) > float(base["avg_anchor_hits"])
        and float(candidate["avg_band_hits"]) >= float(base["avg_band_hits"])
        and int(candidate["zero_anchor"]) <= int(base["zero_anchor"])
    )
    return "candidate" if improved else "reject"
