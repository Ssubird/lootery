from __future__ import annotations

import numpy as np

from co_data_mingpan.domain.features import FeatureBuildRequest, PairwiseFeatureBuilder
from co_data_mingpan.evaluation.expanded_ticket_pool import CandidateTicket
from co_data_mingpan.predict.pairwise_scoring import score_period


class FormulaClassifier:
    def __init__(self) -> None:
        self.calls = 0

    def predict_proba(self, rows: np.ndarray) -> np.ndarray:
        self.calls += 1
        positive = 1.0 / (1.0 + np.exp(-rows.sum(axis=1)))
        return np.column_stack((1.0 - positive, positive))


def candidates() -> tuple[CandidateTicket, ...]:
    return tuple(
        CandidateTicket(ticket=(index, index + 10, index + 20, index + 30, index + 40), source_layer="unit", sampling_weight=1.0)
        for index in range(1, 5)
    )


def test_score_period_batches_predict_proba_and_matches_pairwise_formula() -> None:
    items = candidates()
    features = {
        item.ticket: (float(index), float(index * index), float(index % 2))
        for index, item in enumerate(items, start=1)
    }
    classifier = FormulaClassifier()

    actual = score_period(items, features, classifier)

    expected = {
        item.ticket: float(
            np.mean(
                [
                    1.0 / (1.0 + np.exp(-(np.asarray(features[item.ticket]) - np.asarray(features[other.ticket])).sum()))
                    for other in items
                    if other.ticket != item.ticket
                ]
            )
        )
        for item in items
    }
    assert classifier.calls == 1
    assert actual == expected


def test_pairwise_feature_builder_builds_one_context_per_period() -> None:
    context_calls = 0

    def context_factory(*_args: object) -> object:
        nonlocal context_calls
        context_calls += 1
        return object()

    def feature_function(item: CandidateTicket, _context: object) -> dict[str, float]:
        return {"first": float(item.ticket[0])}

    builder = PairwiseFeatureBuilder(context_factory, feature_function)
    request = FeatureBuildRequest(
        period="2026001",
        candidates=candidates(),
        events={},
        residual_memory={},
        policy_rows={},
        pattern_tables=None,
        feature_index=("first",),
    )

    result = builder.build(request)

    assert context_calls == 1
    assert len(result.features) == len(request.candidates)
