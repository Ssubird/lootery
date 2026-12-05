"""Score-weight configuration and ticket-policy scoring functions."""

from __future__ import annotations

from dataclasses import dataclass

INVALID_SCORE = float("-inf")
ANCHOR_DEPTH = 2
FRONT_DEPTH = 5
BACKFILL_START = 5


@dataclass(frozen=True)
class ScoreWeights:
    base_prob_ge3: float = 3.0
    base_prob_ge4: float = 10.0
    base_consensus: float = 0.08
    base_rank_sum: float = 0.055
    anchor_spread_anchor: float = 1.7
    anchor_spread_backfill: float = 0.6
    top4_fill1_consensus: float = 0.45
    top3_fill2_consensus: float = 0.55
    top3_fill2_balance: float = 1.2
    consensus_consensus: float = 0.9
    consensus_front5: float = 0.12
    neighbor_neighbor: float = 1.2
    neighbor_anchor: float = 0.35
    afp_mingpan_only: float = 1.6
    afp_ret_only: float = 1.0
    afp_front5_excess: float = 0.2
    afp_front5_threshold: int = 3
    afp_consensus: float = 0.45
    hit4_prob_ge3: float = 8.0
    hit4_prob_ge4: float = 24.0
    hit4_consensus: float = 0.2
    hit4_rank_sum: float = 0.08


def base_ticket_score(features, weights: ScoreWeights) -> float:
    return (
        weights.base_prob_ge3 * features.prob_ge3
        + weights.base_prob_ge4 * features.prob_ge4
        + weights.base_consensus * features.consensus_sum
        + balance_score(features)
        - weights.base_rank_sum * features.rank_sum
    )


def balance_score(features) -> float:
    return features.zone_score + features.odd_even_score + features.span_score + features.tail_score


def anchor_spread_score(features, weights: ScoreWeights) -> float:
    if features.anchor_count < ANCHOR_DEPTH or features.backfill_count < 3:
        return INVALID_SCORE
    return (
        base_ticket_score(features, weights)
        + weights.anchor_spread_anchor * features.anchor_count
        + weights.anchor_spread_backfill * features.backfill_count
    )


def top4_fill1_score(features, weights: ScoreWeights) -> float:
    if features.anchor_count < ANCHOR_DEPTH or features.front5_count != 4 or features.backfill_count != 1:
        return INVALID_SCORE
    return (
        base_ticket_score(features, weights)
        + weights.top4_fill1_consensus * features.consensus_sum
        + balance_score(features)
    )


def top3_fill2_score(features, weights: ScoreWeights) -> float:
    if features.anchor_count < ANCHOR_DEPTH or features.front5_count != 3 or features.backfill_count != 2:
        return INVALID_SCORE
    return (
        base_ticket_score(features, weights)
        + weights.top3_fill2_consensus * features.consensus_sum
        + weights.top3_fill2_balance * balance_score(features)
    )


def consensus_score(features, weights: ScoreWeights) -> float:
    return (
        base_ticket_score(features, weights)
        + weights.consensus_consensus * features.consensus_sum
        - weights.consensus_front5 * features.front5_count
    )


def neighbor_score(features, weights: ScoreWeights) -> float:
    return (
        base_ticket_score(features, weights)
        + weights.neighbor_neighbor * features.neighbor_count
        + weights.neighbor_anchor * features.anchor_count
    )


def anti_false_positive_score(features, weights: ScoreWeights) -> float:
    excess = max(0, features.front5_count - int(weights.afp_front5_threshold))
    penalty = (
        weights.afp_mingpan_only * features.mingpan_only_count
        + weights.afp_ret_only * features.ret_only_count
        + weights.afp_front5_excess * excess
    )
    return base_ticket_score(features, weights) + weights.afp_consensus * features.consensus_sum - penalty


def hit4_stable_score(features, weights: ScoreWeights) -> float:
    return (
        weights.hit4_prob_ge3 * features.prob_ge3
        + weights.hit4_prob_ge4 * features.prob_ge4
        + weights.hit4_consensus * features.consensus_sum
        + balance_score(features)
        - weights.hit4_rank_sum * features.rank_sum
    )


def candidate_sort_key(score: float, features) -> tuple[float, int, int]:
    return (float(score), int(features.consensus_sum), -int(features.rank_sum))
