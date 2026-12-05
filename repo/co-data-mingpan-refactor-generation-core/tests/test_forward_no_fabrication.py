"""The open period must be built from real inputs only.

Historical bug: the forward assembly invented a target-period upstream ranking
from the daily fusion line and ten target-period policy tickets from the daily
lines, then fed both to a model that had only ever seen producer-generated
values. The upstream ranking now comes from the producer that wrote every
settled period (checked here to be a full permutation, so a 12-number daily pool
can never pass); the policy tickets have no forward equivalent and were removed
along with the features that read them.
"""

from __future__ import annotations

from dataclasses import fields

import pytest

from co_data_mingpan.domain.candidates import (
    CandidateBuildRequest,
    ExpandedPoolCandidateBuilder,
)
from co_data_mingpan.domain.features import FeatureBuildRequest, PairwiseFeatureBuilder
from co_data_mingpan.domain.forward import (
    ForwardBuildRequest,
    ForwardServices,
    build_forward_inputs,
)
from co_data_mingpan.evaluation.expanded_ticket_pool import CandidatePoolConfig
from co_data_mingpan.predict import pairwise_ticket_verifier as verifier
from co_data_mingpan.predict import verifier_generation
from co_data_mingpan.predict.ticket_feature_index import FEATURE_INDEX, RETIRED_FEATURES

TARGET = "2026220"
SETTLED = tuple(str(2026180 + index) for index in range(40))
SLOT_SIZE = 20
FABRICATED_INPUTS = {"daily", "history"}
UNIVERSE = tuple(range(1, 81))


def residual_memory() -> dict[str, object]:
    slots = [
        list(range(1, SLOT_SIZE + 1)),
        list(range(11, SLOT_SIZE + 11)),
        list(range(21, SLOT_SIZE + 21)),
    ]
    return {
        "source_names": ["protected_augmented", "residual_tail_only", "underpredicted_pool"],
        "historical_rankings_by_period": {period: slots for period in SETTLED},
        "current_rankings": slots,
    }


def train_rows() -> list[dict[str, object]]:
    return [
        {
            "period": period,
            "policy": policy,
            "ticket": [1, 2, 3, 4, 5],
            "hits": 4 if policy == "raw_top5" else 1,
        }
        for period in SETTLED
        for policy in ("raw_top5", "top3_fill2")
    ]


def actual_by_period() -> dict[str, set[int]]:
    return {period: set(range(1, 21)) for period in SETTLED}


def request(**overrides: object) -> ForwardBuildRequest:
    values: dict[str, object] = {
        "target_period": TARGET,
        "upstream_rankings": {period: list(UNIVERSE) for period in SETTLED},
        "current_upstream_ranking": list(UNIVERSE),
        "residual_memory": residual_memory(),
        "train_rows": train_rows(),
        "actual_by_period": actual_by_period(),
        "candidate_config": CandidatePoolConfig(),
        "feature_index": tuple(FEATURE_INDEX),
    }
    values.update(overrides)
    return ForwardBuildRequest(**values)


def services() -> ForwardServices:
    return ForwardServices(
        candidate_builder=ExpandedPoolCandidateBuilder(),
        feature_builder=PairwiseFeatureBuilder(
            verifier.build_feature_context,
            verifier.feature_dict_from_context,
        ),
    )


def test_forward_request_cannot_carry_a_fabricated_target_period_input() -> None:
    names = {field.name for field in fields(ForwardBuildRequest)}

    assert not names & FABRICATED_INPUTS


def test_verifier_adapter_cannot_reintroduce_fabricated_inputs() -> None:
    names = {field.name for field in fields(verifier_generation.VerifierForwardRequest)}

    assert not names & FABRICATED_INPUTS
    assert {"upstream_rankings", "current_upstream_ranking"} <= names


def test_candidate_request_has_no_slot_for_upstream_or_baseline_tickets() -> None:
    names = {field.name for field in fields(CandidateBuildRequest)}

    assert "upstream_ranking" not in names
    assert "baseline_tickets" not in names


def test_feature_request_has_no_policy_ticket_slot_for_the_target() -> None:
    """Policy rows arrive as settled history only; there is no target-period slot."""
    assert "baseline_tickets" not in {field.name for field in fields(FeatureBuildRequest)}


def test_no_retired_feature_survives_in_the_live_index() -> None:
    assert not set(FEATURE_INDEX) & set(RETIRED_FEATURES)
    assert len(FEATURE_INDEX) == len(set(FEATURE_INDEX))


def test_open_period_builds_without_any_daily_report() -> None:
    result = build_forward_inputs(
        request(),
        services(),
    )

    assert result.candidates
    assert len(result.features) == len(result.candidates)
    assert all(len(vector) == len(FEATURE_INDEX) for vector in result.features.values())


def test_every_candidate_layer_comes_from_a_real_forward_input() -> None:
    result = build_forward_inputs(
        request(),
        services(),
    )

    layers = {item.source_layer for item in result.candidates}

    assert layers <= {"residual_aug", "source_gate", "cadence", "pair_lift", "hub_anchored"}
    assert "baseline" not in layers
    assert "top_prob" not in layers


def test_stale_residual_memory_still_stops_the_forecast() -> None:
    stale = residual_memory()
    del stale["historical_rankings_by_period"][SETTLED[-1]]

    with pytest.raises(ValueError, match="trained through"):
        build_forward_inputs(request(residual_memory=stale), services())


def test_a_daily_pool_cannot_pass_as_the_upstream_ranking() -> None:
    """The old bug fed a 12-number daily pool padded to 80; parity now rejects it."""
    with pytest.raises(ValueError, match="permutation"):
        build_forward_inputs(request(current_upstream_ranking=list(range(1, 13))), services())


def test_upstream_ranking_with_duplicates_is_rejected() -> None:
    duplicated = [1, *range(1, 80)]

    with pytest.raises(ValueError, match="permutation"):
        build_forward_inputs(request(current_upstream_ranking=duplicated), services())
