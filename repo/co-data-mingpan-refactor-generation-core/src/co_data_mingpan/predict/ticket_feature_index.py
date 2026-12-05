"""Feature index for the pairwise ticket verifier."""

# Ticket geometry plus statistics over the upstream ranking. The upstream slot is
# real for the open period too: the base-events producer publishes the target
# period's own ranking in ranking_candidate_cache.current_by_name, so nothing here
# is fabricated. What is gone is everything that needed target-period POLICY
# TICKETS, which have no forward equivalent.
BASE_KEYS = (
    "zone_score",
    "odd_even_score",
    "span_score",
    "tail_score",
    "rank_sum",
    "rank_product",
    "anchor_count",
    "front5_count",
    "backfill_count",
    "reciprocal_rank_sum",
    "reciprocal_rank_sum_low3",
    "reciprocal_rank_sum_low4",
    "reciprocal_rank_product",
)
RESIDUAL_KEYS = (
    "residual_aug20_overlap",
    "residual_aug5_overlap",
    "residual_underpredicted_overlap",
)
PATTERN_KEYS = (
    "pair_strength_sum",
    "pair_strength_max",
    "pair_strength_min",
    "pair_strength_range",
    "triple_strength_top",
    "hub_top20_count",
    "hub_score_sum",
)
CADENCE_KEYS = (
    "period_top3_fill2_last60_block5_wilson_lb",
    "period_raw_top5_last60_block5_wilson_lb",
    "period_top3_fill2_last60_hit4_count",
    "period_raw_top5_last60_hit4_count",
)
SOURCE_KEYS = (
    "source_residual_aug",
    "source_source_gate",
    "source_cadence",
    "source_pair_lift",
    "source_hub_anchored",
)

FEATURE_INDEX = BASE_KEYS + RESIDUAL_KEYS + PATTERN_KEYS + CADENCE_KEYS + SOURCE_KEYS
assert len(FEATURE_INDEX) == 32, f"expected 32 features, got {len(FEATURE_INDEX)}"

# The four base features were once named ev_roi / prob_ge3 / prob_ge4 / prob_hit5.
# None of them was the quantity its name claimed: they are reciprocal-rank
# statistics over the ticket in ascending NUMBER order, so the "low3"/"low4"
# variants cover the three and four numerically smallest numbers, not the best
# ranked ones. The old names also collided with evaluation.xuan5_ticket_policy,
# where the same four names do carry genuine payout-table probabilities.
# Only the names changed — values and positions are untouched — so artifacts
# published under the legacy index stay directly comparable once mapped.
LEGACY_FEATURE_NAMES: dict[str, str] = {
    "ev_roi": "reciprocal_rank_sum",
    "prob_ge3": "reciprocal_rank_sum_low3",
    "prob_ge4": "reciprocal_rank_sum_low4",
    "prob_hit5": "reciprocal_rank_product",
}


# Retired 2026-08-19 together with the fabricated target-period inputs they read.
# Archived artifacts list them in their own feature_index; keeping the reason here
# means an old artifact can still be read without guessing what the column was.
RETIRED_FEATURES: dict[str, str] = {
    "consensus_sum": "target-period policy tickets (fabricated at serve time)",
    "jaccard_to_period_top3_fill2": "target-period policy tickets (fabricated at serve time)",
    "jaccard_to_period_raw_top5": "target-period policy tickets (fabricated at serve time)",
    "source_baseline": "candidate layer removed with the target-period policy tickets",
    "source_top_prob": "candidate layer removed with the target-period upstream ranking",
    "neighbor_count": "hardcoded 0.0 in every row ever produced",
    "mingpan_only_count": "hardcoded 0.0 in every row ever produced",
    "ret_only_count": "hardcoded 0.0 in every row ever produced",
    "pattern_repeat_jaccard_max": "always 0.0: the verifier passed an empty hit4+ ticket set",
}


def canonical_feature_index(names: tuple[str, ...]) -> tuple[str, ...]:
    """Map a possibly-legacy feature index onto today's names, order preserved."""
    return tuple(LEGACY_FEATURE_NAMES.get(name, name) for name in names)


def live_feature_index(names: tuple[str, ...]) -> tuple[str, ...]:
    """Drop retired columns from an archived feature index, order preserved."""
    canonical = canonical_feature_index(names)
    retired = set(RETIRED_FEATURES) | set(LEGACY_FEATURE_NAMES)
    return tuple(name for name in canonical if name not in retired)
