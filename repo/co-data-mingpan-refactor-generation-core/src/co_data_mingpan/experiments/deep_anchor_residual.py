"""DeepSet-style walk-forward residual calibrator for focused-anchor offsets."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from co_data_mingpan.anchor_pipeline import focused_anchor_model as focused_anchor
from co_data_mingpan.anchor_pipeline.anchor_features import AnchorRow, inside
from co_data_mingpan.data.json_io import write_json

MIN_TRAIN_PERIODS = 12
EPOCHS = 100
LEARNING_RATE = 0.01
HIDDEN_SIZE = 32
SEED = 20260712
OFFSETS = (-1, 0, 1)
GATE_THRESHOLDS = (0.02, 0.05, 0.10)
HOLDOUT_PERIODS = 12


@dataclass(frozen=True)
class CandidateBatch:
    features: np.ndarray
    labels: np.ndarray
    groups: tuple[tuple[str, int, int], ...]


class DeepOffsetNet(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE // 2),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def run(output_path: Path) -> dict[str, object]:
    seed_everything()
    config = focused_anchor.parse_args([])
    context = focused_anchor.build_context(config)
    periods = focused_anchor.select_periods(context)
    rows = [focused_anchor.build_focused_row(context, period) for period in periods]
    current = focused_anchor.build_focused_row(
        context,
        focused_anchor.latest_daily_period(config.latest_daily, context.daily_by_period),
    )
    strategy_names = ("center", "rolling_offset", "logit", "deep_set", "deep_blend", *gate_names())
    strategies = {name: [] for name in strategy_names}
    details = []
    for index in range(MIN_TRAIN_PERIODS, len(rows)):
        result = evaluate_period(rows[:index], rows[index])
        details.append(result)
        for name, hits in result["representative_hits"].items():
            strategies[name].append(int(hits))
    summaries = {name: summarize(hits) for name, hits in strategies.items()}
    gate_selection = select_gate(details)
    ranking = sorted(summaries, key=lambda name: summary_key(summaries[name]), reverse=True)
    history_draws = tuple(numbers for _, numbers, _ in context.history)
    current_view = predict_current(rows, current, str(gate_selection["winner"]), history_draws)
    payload = {
        "experiment": "deep_anchor_residual",
        "architecture": {
            "input": "candidate features + permutation-invariant mean of top5 anchor-center features + offset encoding",
            "output": "probability that anchor+offset appears in next draw",
            "network": f"MLP({len(focused_anchor.FOCUSED_FEATURE_KEYS) * 2 + 4},{HIDDEN_SIZE},{HIDDEN_SIZE // 2},1)",
            "training": f"expanding walk-forward; min_train={MIN_TRAIN_PERIODS}; epochs={EPOCHS}",
        },
        "scope": {"periods": len(details), "first": details[0]["period"], "last": details[-1]["period"]},
        "random_expected_representative_hits": 1.25,
        "summaries": summaries,
        "deep_blend_vs_center": paired_randomization(details, "deep_blend", "center"),
        "conservative_gate": gate_selection,
        "ranking": ranking,
        "rows": details,
        "current": current_view,
    }
    write_json(output_path, payload)
    return payload


def evaluate_period(train_rows: Sequence[AnchorRow], test_row: AnchorRow) -> dict[str, object]:
    train_batch = build_batch(train_rows)
    test_anchors = anchors_for(test_row)
    test_batch = build_test_batch(test_row, test_anchors)
    logit = fit_logit(train_batch)
    deep = fit_deep(train_batch)
    logit_scores = prediction_scores(logit, test_batch, "logit")
    deep_scores = prediction_scores(deep, test_batch, "deep")
    blend_scores = (logit_scores + deep_scores) / 2.0
    choices = {
        "center": tuple(test_anchors),
        "rolling_offset": rolling_offset_choices(train_rows, test_anchors),
        "logit": model_choices(logit, test_batch, test_anchors, "logit"),
        "deep_set": model_choices(deep, test_batch, test_anchors, "deep"),
        "deep_blend": choices_from_scores(blend_scores, test_batch, test_anchors),
    }
    choices.update(gated_choices(blend_scores, test_batch, test_anchors))
    actual = set(test_row.actual or ())
    return {
        "period": test_row.period,
        "choices": {name: list(values) for name, values in choices.items()},
        "representative_hits": {name: len(set(values) & actual) for name, values in choices.items()},
        "actual": sorted(actual),
    }


def predict_current(
    rows: Sequence[AnchorRow],
    current: AnchorRow,
    winner: str,
    history_draws: Sequence[frozenset[int]],
) -> dict[str, object]:
    anchors = anchors_for(current)
    batch = build_batch(rows)
    test_batch = build_test_batch(current, anchors)
    logit = fit_logit(batch)
    deep = fit_deep(batch)
    logit_scores = prediction_scores(logit, test_batch, "logit")
    deep_scores = prediction_scores(deep, test_batch, "deep")
    blend_scores = (logit_scores + deep_scores) / 2.0
    choices = {
        "center": tuple(anchors),
        "rolling_offset": rolling_offset_choices(rows, anchors),
        "logit": model_choices(logit, test_batch, anchors, "logit"),
        "deep_set": model_choices(deep, test_batch, anchors, "deep"),
        "deep_blend": choices_from_scores(blend_scores, test_batch, anchors),
    }
    choices.update(gated_choices(blend_scores, test_batch, anchors))
    selected = choices[winner]
    hot = Counter(number for draw in history_draws[-20:] for number in draw)
    supplement = max((number for number in focused_anchor.number_range() if number not in selected), key=lambda number: (hot[number], -number))
    ticket6 = tuple(sorted((*selected, supplement)))
    return {
        "target_period": current.period,
        "anchors": list(anchors),
        "winner": winner,
        "choices": {name: list(values) for name, values in choices.items()},
        "selected": list(selected),
        "hot20_supplement": supplement,
        "ticket6": list(ticket6),
        "copy_text": "-".join(f"{number:02d}" for number in ticket6),
    }


def build_batch(rows: Sequence[AnchorRow]) -> CandidateBatch:
    features = []
    labels = []
    groups = []
    for row in rows:
        anchors = anchors_for(row)
        pooled = pooled_anchor_features(row, anchors)
        actual = set(row.actual or ())
        for candidate in focused_anchor.number_range():
            anchor = min(anchors, key=lambda value: (abs(value - candidate), value))
            offset = candidate - anchor
            features.append(candidate_features(row, candidate, anchor, offset, pooled))
            labels.append(int(candidate in actual))
            groups.append((row.period, anchor, candidate))
    return CandidateBatch(np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.float32), tuple(groups))


def build_test_batch(row: AnchorRow, anchors: Sequence[int]) -> CandidateBatch:
    pooled = pooled_anchor_features(row, anchors)
    features = []
    groups = []
    for anchor in anchors:
        for offset in OFFSETS:
            candidate = anchor + offset
            if inside(candidate):
                features.append(candidate_features(row, candidate, anchor, offset, pooled))
                groups.append((row.period, anchor, candidate))
    return CandidateBatch(np.asarray(features, dtype=np.float32), np.zeros(len(features), dtype=np.float32), tuple(groups))


def anchors_for(row: AnchorRow) -> tuple[int, ...]:
    return tuple(focused_anchor.choose_by_weights(row, focused_anchor.STATIC_WEIGHTS, 5, focused_anchor.SPREAD_DISTANCE))


def pooled_anchor_features(row: AnchorRow, anchors: Sequence[int]) -> np.ndarray:
    matrix = np.asarray([[float(row.features[number].get(key, 0.0)) for key in focused_anchor.FOCUSED_FEATURE_KEYS] for number in anchors])
    return matrix.mean(axis=0)


def candidate_features(
    row: AnchorRow,
    candidate: int,
    anchor: int,
    offset: int,
    pooled: np.ndarray,
) -> np.ndarray:
    local = np.asarray([float(row.features[candidate].get(key, 0.0)) for key in focused_anchor.FOCUSED_FEATURE_KEYS])
    offset_features = np.asarray([float(offset == -1), float(offset == 0), float(offset == 1), anchor / 80.0])
    return np.concatenate((local, pooled, offset_features))


def fit_logit(batch: CandidateBatch) -> tuple[LogisticRegression, np.ndarray, np.ndarray]:
    mean, scale = normalization(batch.features)
    model = LogisticRegression(C=0.2, class_weight="balanced", max_iter=500, random_state=SEED)
    model.fit((batch.features - mean) / scale, batch.labels.astype(int))
    return model, mean, scale


def fit_deep(batch: CandidateBatch) -> tuple[DeepOffsetNet, np.ndarray, np.ndarray]:
    seed_everything()
    mean, scale = normalization(batch.features)
    x = torch.tensor((batch.features - mean) / scale, dtype=torch.float32)
    y = torch.tensor(batch.labels, dtype=torch.float32)
    model = DeepOffsetNet(x.shape[1])
    positives = max(1.0, float(y.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - positives) / positives))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    model.train()
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
    return model.eval(), mean, scale


def model_choices(
    fitted: tuple[Any, np.ndarray, np.ndarray],
    batch: CandidateBatch,
    anchors: Sequence[int],
    kind: str,
) -> tuple[int, ...]:
    scores = prediction_scores(fitted, batch, kind)
    return choices_from_scores(scores, batch, anchors)


def blended_choices(
    logit: tuple[Any, np.ndarray, np.ndarray],
    deep: tuple[Any, np.ndarray, np.ndarray],
    batch: CandidateBatch,
    anchors: Sequence[int],
) -> tuple[int, ...]:
    scores = (prediction_scores(logit, batch, "logit") + prediction_scores(deep, batch, "deep")) / 2.0
    return choices_from_scores(scores, batch, anchors)


def gate_names() -> tuple[str, ...]:
    return tuple(f"gate_{threshold:.2f}" for threshold in GATE_THRESHOLDS)


def gated_choices(
    scores: Sequence[float], batch: CandidateBatch, anchors: Sequence[int]
) -> dict[str, tuple[int, ...]]:
    grouped = scores_by_anchor(scores, batch, anchors)
    return {
        name: tuple(gated_choice(grouped[anchor], anchor, threshold) for anchor in anchors)
        for name, threshold in zip(gate_names(), GATE_THRESHOLDS)
    }


def gated_choice(candidates: Sequence[tuple[float, int]], anchor: int, threshold: float) -> int:
    center_score = next(score for score, candidate in candidates if candidate == anchor)
    best_score, best_candidate = max(
        candidates,
        key=lambda item: (item[0], -abs(item[1] - anchor), -item[1]),
    )
    return best_candidate if best_score - center_score >= threshold else anchor


def prediction_scores(
    fitted: tuple[Any, np.ndarray, np.ndarray], batch: CandidateBatch, kind: str
) -> np.ndarray:
    model, mean, scale = fitted
    x = (batch.features - mean) / scale
    if kind == "logit":
        return model.predict_proba(x)[:, 1]
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(x, dtype=torch.float32))).numpy()


def choices_from_scores(
    scores: Sequence[float], batch: CandidateBatch, anchors: Sequence[int]
) -> tuple[int, ...]:
    by_anchor = scores_by_anchor(scores, batch, anchors)
    return tuple(max(by_anchor[anchor], key=lambda item: (item[0], -abs(item[1] - anchor), -item[1]))[1] for anchor in anchors)


def scores_by_anchor(
    scores: Sequence[float], batch: CandidateBatch, anchors: Sequence[int]
) -> dict[int, list[tuple[float, int]]]:
    grouped: dict[int, list[tuple[float, int]]] = {anchor: [] for anchor in anchors}
    for score, (_, anchor, candidate) in zip(scores, batch.groups):
        grouped[anchor].append((float(score), candidate))
    return grouped


def rolling_offset_choices(rows: Sequence[AnchorRow], anchors: Sequence[int]) -> tuple[int, ...]:
    scores = {offset: 0 for offset in OFFSETS}
    for row in rows[-20:]:
        actual = set(row.actual or ())
        for anchor in anchors_for(row):
            for offset in OFFSETS:
                scores[offset] += int(anchor + offset in actual)
    best_offset = max(OFFSETS, key=lambda offset: (scores[offset], -abs(offset), -offset))
    return tuple(anchor + best_offset if inside(anchor + best_offset) else anchor for anchor in anchors)


def normalization(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def summarize(hits: Sequence[int]) -> dict[str, object]:
    return {
        "n": len(hits),
        "avg_hits": round(sum(hits) / len(hits), 6),
        "lift_vs_random": round(sum(hits) / len(hits) - 1.25, 6),
        "ge3": sum(hit >= 3 for hit in hits),
        "ge4": sum(hit >= 4 for hit in hits),
        "zero": sum(hit == 0 for hit in hits),
        "last12": list(hits[-12:]),
    }


def summary_key(summary: Mapping[str, object]) -> tuple[float, int, int, int]:
    return (
        float(summary["avg_hits"]),
        int(summary["ge3"]),
        int(summary["ge4"]),
        -int(summary["zero"]),
    )


def select_gate(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    split = max(1, len(rows) - HOLDOUT_PERIODS)
    development = rows[:split]
    holdout = rows[split:]
    winner = max(
        gate_names(),
        key=lambda name: summary_key(summarize([int(row["representative_hits"][name]) for row in development])),
    )
    return {
        "winner": winner,
        "development": compare_strategy(development, winner),
        "holdout": compare_strategy(holdout, winner),
        "selection_rule": "threshold selected on development periods only; final 12 periods held out",
    }


def compare_strategy(rows: Sequence[Mapping[str, object]], candidate: str) -> dict[str, object]:
    hits = [int(row["representative_hits"][candidate]) for row in rows]
    center = [int(row["representative_hits"]["center"]) for row in rows]
    return {
        "periods": len(rows),
        "candidate": summarize(hits),
        "center": summarize(center),
        "paired": paired_randomization(rows, candidate, "center"),
    }


def paired_randomization(
    rows: Sequence[Mapping[str, object]], candidate: str, baseline: str, *, simulations: int = 20_000
) -> dict[str, object]:
    differences = [
        int(row["representative_hits"][candidate]) - int(row["representative_hits"][baseline])
        for row in rows
    ]
    observed = abs(sum(differences) / len(differences))
    rng = random.Random(SEED)
    extreme = 0
    for _ in range(simulations):
        randomized = sum(value if rng.random() < 0.5 else -value for value in differences) / len(differences)
        extreme += int(abs(randomized) >= observed - 1e-12)
    return {
        "n": len(differences),
        "mean_hit_delta": round(sum(differences) / len(differences), 6),
        "wins": sum(value > 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "losses": sum(value < 0 for value in differences),
        "randomization_p_two_sided": round((extreme + 1) / (simulations + 1), 6),
    }


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
