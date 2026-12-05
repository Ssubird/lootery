"""Training and batched scoring for the pairwise ticket verifier."""

from __future__ import annotations

import random
import statistics
from itertools import combinations
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from co_data_mingpan.evaluation.expanded_ticket_pool import CandidateTicket
from co_data_mingpan.predict.ticket_preference import PAIR_MARGIN, preference_score


class PairwiseTrainingConfig(Protocol):
    warmup_periods: int
    refit_every: int
    max_pairs_per_period: int
    classifier_seed: int
    classifier_family: str


def walk_forward_pairwise(
    periods: Sequence[str],
    candidates: Mapping[str, Sequence[CandidateTicket]],
    features: Mapping[str, Mapping[tuple[int, ...], Sequence[float]]],
    evaluations: Mapping[str, Mapping[tuple[int, ...], Mapping[str, Any]]],
    config: PairwiseTrainingConfig,
) -> tuple[dict[str, dict[tuple[int, ...], float]], int]:
    scores: dict[str, dict[tuple[int, ...], float]] = {}
    classifier = None
    last_fit = 0
    training_pairs = 0
    for index, period in enumerate(periods):
        if _requires_refit(index, last_fit, classifier, config):
            x, y = pairwise_dataset(periods[:index], features, evaluations, config)
            classifier = make_classifier(config)
            classifier.fit(x, y)
            training_pairs = max(training_pairs, len(y))
            last_fit = index
        scores[period] = score_period(candidates[period], features[period], classifier)
    return scores, training_pairs


def _requires_refit(
    index: int,
    last_fit: int,
    classifier: Any | None,
    config: PairwiseTrainingConfig,
) -> bool:
    return index >= config.warmup_periods and (
        classifier is None or index - last_fit >= config.refit_every
    )


def make_classifier(config: PairwiseTrainingConfig) -> Any:
    family = config.classifier_family
    if family == "histgbm":
        return HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_depth=4,
            random_state=config.classifier_seed,
        )
    if family == "logistic":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(max_iter=1000)
    if family == "mlp":
        from sklearn.neural_network import MLPClassifier

        return MLPClassifier(
            hidden_layer_sizes=(64, 64),
            max_iter=300,
            random_state=config.classifier_seed,
        )
    raise ValueError(f"unknown classifier_family: {family}")


def pairwise_dataset(
    periods: Sequence[str],
    features: Mapping[str, Any],
    evaluations: Mapping[str, Any],
    config: PairwiseTrainingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(config.classifier_seed + len(periods))
    xs: list[np.ndarray] = []
    ys: list[int] = []
    roi_values = [
        float(value["net_profit_no_hit5"])
        for period in periods
        for value in evaluations[period].values()
    ]
    roi_mean = statistics.mean(roi_values) if roi_values else 0.0
    roi_std = statistics.pstdev(roi_values) if len(roi_values) > 1 else 1.0
    for period in periods:
        preferences = {
            ticket: preference_score(value, roi_mean=roi_mean, roi_std=roi_std)
            for ticket, value in evaluations[period].items()
        }
        pairs = list(combinations(preferences, 2))
        rng.shuffle(pairs)
        _append_period_pairs(
            pairs[: config.max_pairs_per_period],
            preferences,
            features[period],
            xs,
            ys,
        )
    if not xs or len(set(ys)) < 2:
        raise ValueError("pairwise dataset has insufficient label diversity")
    return np.vstack(xs), np.asarray(ys, dtype=np.int32)


def _append_period_pairs(
    pairs: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    preferences: Mapping[tuple[int, ...], float],
    features: Mapping[tuple[int, ...], Sequence[float]],
    xs: list[np.ndarray],
    ys: list[int],
) -> None:
    for left, right in pairs:
        difference = preferences[left] - preferences[right]
        if abs(difference) < PAIR_MARGIN:
            continue
        xs.append(np.asarray(features[left]) - np.asarray(features[right]))
        ys.append(1 if difference > 0 else 0)


def score_period(
    items: Sequence[CandidateTicket],
    feature_map: Mapping[tuple[int, ...], Sequence[float]],
    classifier: Any | None,
) -> dict[tuple[int, ...], float]:
    if classifier is None:
        return {item.ticket: 0.0 for item in items}
    tickets = tuple(item.ticket for item in items)
    if len(tickets) == 1:
        return {tickets[0]: 0.0}
    vectors = np.asarray([feature_map[ticket] for ticket in tickets], dtype=np.float64)
    left_indices, right_indices = _comparison_indices(len(tickets))
    probabilities = classifier.predict_proba(
        vectors[left_indices] - vectors[right_indices]
    )[:, 1]
    mean_scores = probabilities.reshape(len(tickets), len(tickets) - 1).mean(axis=1)
    return {ticket: float(mean_scores[index]) for index, ticket in enumerate(tickets)}


def _comparison_indices(size: int) -> tuple[np.ndarray, np.ndarray]:
    left = np.repeat(np.arange(size), size - 1)
    right = np.concatenate(
        [
            np.concatenate((np.arange(index), np.arange(index + 1, size)))
            for index in range(size)
        ]
    )
    return left, right
