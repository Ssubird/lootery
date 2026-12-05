"""The verifier's base features must be named for what they compute.

Historical bug: four features were called ev_roi / prob_ge3 / prob_ge4 /
prob_hit5 while actually being reciprocal-rank statistics — and the same four
names carry genuine payout-table probabilities in evaluation.xuan5_ticket_policy,
so one codebase had two meanings for one set of names. Renaming them is safe
only if artifacts published under the legacy index stay readable, which is what
``canonical_feature_index`` guarantees.
"""

from __future__ import annotations

from co_data_mingpan.predict.pairwise_ticket_verifier import ticket_shape_features
from co_data_mingpan.predict.ticket_feature_index import (
    FEATURE_INDEX,
    LEGACY_FEATURE_NAMES,
    RETIRED_FEATURES,
    canonical_feature_index,
    live_feature_index,
)

TICKET = (3, 7, 14, 26, 67)


def test_no_feature_claims_to_be_a_probability_or_an_ev() -> None:
    assert not [name for name in FEATURE_INDEX if name.startswith(("prob_", "ev_"))]


def test_legacy_names_map_onto_current_names_in_place() -> None:
    legacy = ("rank_sum", "ev_roi", "prob_ge3", "prob_ge4", "prob_hit5", "zone_score")

    mapped = canonical_feature_index(legacy)

    assert mapped == (
        "rank_sum",
        "reciprocal_rank_sum",
        "reciprocal_rank_sum_low3",
        "reciprocal_rank_sum_low4",
        "reciprocal_rank_product",
        "zone_score",
    )
    assert canonical_feature_index(FEATURE_INDEX) == FEATURE_INDEX


def test_retired_names_are_dropped_from_an_archived_index() -> None:
    archived = (
        "rank_sum",
        "consensus_sum",
        "zone_score",
        "neighbor_count",
        "residual_aug5_overlap",
        "jaccard_to_period_raw_top5",
    )

    assert live_feature_index(archived) == ("rank_sum", "zone_score", "residual_aug5_overlap")
    assert live_feature_index(FEATURE_INDEX) == FEATURE_INDEX


def test_every_retired_name_records_why_it_went() -> None:
    assert not set(RETIRED_FEATURES) & set(FEATURE_INDEX)
    assert all(reason for reason in RETIRED_FEATURES.values())


def test_surviving_features_need_no_target_period_input() -> None:
    """Ticket geometry is the only base feature left; it needs the ticket alone."""
    values = ticket_shape_features(TICKET)

    assert sorted(values) == ["odd_even_score", "span_score", "tail_score", "zone_score"]
    assert values["span_score"] == 67 - 3
    assert values["zone_score"] == 4.0
