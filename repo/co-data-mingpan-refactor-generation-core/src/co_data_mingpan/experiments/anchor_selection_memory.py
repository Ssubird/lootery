"""Walk-forward test for reducing repeated focused-anchor selections."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from co_data_mingpan.anchor_pipeline.anchor_first_lab import evaluate_anchor_choice
from co_data_mingpan.anchor_pipeline.focused_anchor_model import (
    FOCUSED_STATIC_WEIGHTS,
    AnchorRow,
    choose_by_scores,
    normalized,
    summarize_with_lift,
    weight_scores,
)

WINDOWS = (4, 8, 12)
PENALTIES = (0.1, 0.2, 0.3)
ANCHOR_COUNT = 2
SPREAD_DISTANCE = 4
HOLDOUT_SIZE = 12


@dataclass(frozen=True)
class MemoryConfig:
    window: int
    penalty: float


def run(rows: Sequence[AnchorRow]) -> dict[str, Any]:
    baseline_rows = evaluate_baseline(rows)
    baseline = summarize_with_lift(baseline_rows, ANCHOR_COUNT)
    baseline["dev"] = summarize_with_lift(baseline_rows[:-HOLDOUT_SIZE], ANCHOR_COUNT)
    baseline["held_out"] = summarize_with_lift(baseline_rows[-HOLDOUT_SIZE:], ANCHOR_COUNT)
    variants = [evaluate_memory(rows, MemoryConfig(window, penalty)) for window in WINDOWS for penalty in PENALTIES]
    selected = max(variants, key=dev_rank)
    return {
        "periods": len(rows),
        "baseline": baseline,
        "variants": variants,
        "selected_on_dev": {"window": selected["window"], "penalty": selected["penalty"]},
        "verdict": verdict(baseline, selected),
    }


def evaluate_baseline(rows: Sequence[AnchorRow]) -> list[dict[str, Any]]:
    return [
        evaluate_anchor_choice(
            row,
            choose_by_scores(weight_scores(row, FOCUSED_STATIC_WEIGHTS), ANCHOR_COUNT, SPREAD_DISTANCE),
        )
        for row in rows
    ]


def evaluate_memory(rows: Sequence[AnchorRow], config: MemoryConfig) -> dict[str, Any]:
    memory: deque[tuple[int, ...]] = deque(maxlen=config.window)
    evaluated: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    for row in rows:
        scores = memory_scores(row, memory, config)
        anchors = tuple(choose_by_scores(scores, ANCHOR_COUNT, SPREAD_DISTANCE))
        evaluated.append(evaluate_anchor_choice(row, anchors))
        selected_rows.append({"period": row.period, "anchors": list(anchors)})
        memory.append(anchors)
    summary = summarize_with_lift(evaluated, ANCHOR_COUNT)
    return {
        "window": config.window,
        "penalty": config.penalty,
        **summary,
        "dev": summarize_with_lift(evaluated[:-HOLDOUT_SIZE], ANCHOR_COUNT),
        "held_out": summarize_with_lift(evaluated[-HOLDOUT_SIZE:], ANCHOR_COUNT),
        "repeat_rate": repeat_rate(selected_rows),
        "last6": selected_rows[-6:],
    }


def memory_scores(
    row: AnchorRow,
    memory: Sequence[Sequence[int]],
    config: MemoryConfig,
) -> dict[int, float]:
    scores = normalized(weight_scores(row, FOCUSED_STATIC_WEIGHTS))
    if not memory:
        return scores
    counts: dict[int, int] = {}
    for anchors in memory:
        for anchor in anchors:
            counts[anchor] = counts.get(anchor, 0) + 1
    denominator = float(len(memory))
    return {
        number: score - config.penalty * counts.get(number, 0) / denominator
        for number, score in scores.items()
    }


def repeat_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    if len(rows) < 2:
        return 0.0
    overlaps = [
        bool(set(rows[index]["anchors"]) & set(rows[index - 1]["anchors"]))
        for index in range(1, len(rows))
    ]
    return round(sum(overlaps) / len(overlaps), 6)


def dev_rank(row: Mapping[str, Any]) -> tuple[float, float, float]:
    dev = row["dev"]
    return float(dev["avg_anchor_hits"]), float(dev["avg_band_hits"]), -float(row["penalty"])


def verdict(baseline: Mapping[str, Any], selected: Mapping[str, Any]) -> str:
    base = baseline["held_out"]
    candidate = selected["held_out"]
    improved = (
        float(candidate["avg_anchor_hits"]) > float(base["avg_anchor_hits"])
        and float(candidate["avg_band_hits"]) >= float(base["avg_band_hits"])
        and int(candidate["zero_anchor"]) <= int(base["zero_anchor"])
    )
    return "candidate" if improved else "reject"
