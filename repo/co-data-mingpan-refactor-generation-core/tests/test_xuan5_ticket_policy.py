from __future__ import annotations

from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.evaluation.xuan5_ticket_policy import (
    POLICIES,
    Xuan5TicketPolicyConfig,
    build_policy_decisions,
    choose_policy_tickets,
    evaluate_xuan5_ticket_policies,
    hit_probabilities_5,
)


def rankings() -> dict[str, tuple[int, ...]]:
    base = tuple(range(1, 81))
    residual = tuple([2, 1, 8, 9, 10, *range(3, 8), *range(11, 81)])
    ret = tuple([1, 2, 11, 12, 13, *range(3, 11), *range(14, 81)])
    mingpan = tuple([1, 2, 14, 15, 16, *range(3, 14), *range(17, 81)])
    front = tuple([2, 1, 8, 9, 10, *range(3, 8), *range(11, 81)])
    return {
        "gpt_data": base,
        "front8_companion_fill_data": front,
        "gpt_data_residual": residual,
        "ret_v2_blend_gpt_data": ret,
        "calibrated_mingpan_companion": mingpan,
    }


def test_choose_policy_tickets_enumerates_named_policies() -> None:
    probs = {number: 0.25 for number in range(1, 81)}
    decisions = choose_policy_tickets("2026001", rankings(), probs, config=Xuan5TicketPolicyConfig())

    assert tuple(decision.policy for decision in decisions) == POLICIES
    assert decisions[0].ticket == (1, 2, 3, 4, 5)
    assert all(len(decision.ticket) == 5 for decision in decisions)


def test_anchor_spread_uses_anchors_and_backfill() -> None:
    probs = {number: 0.25 for number in range(1, 81)}
    decisions = choose_policy_tickets("2026001", rankings(), probs, config=Xuan5TicketPolicyConfig())
    anchor = {decision.policy: decision for decision in decisions}["anchor_spread"]

    assert {1, 2}.issubset(anchor.ticket)
    assert anchor.features.backfill_count >= 3


def test_evaluate_xuan5_policy_reports_no_hit5_roi() -> None:
    event_rows = {
        name: (
            RankingEvent("2026001", name, ranking, frozenset({1, 2, 3, 4, 5})),
        )
        for name, ranking in rankings().items()
    }

    report = evaluate_xuan5_ticket_policies(event_rows, config=Xuan5TicketPolicyConfig(), multiplier=1)

    raw = report["summary"]["raw_top5"]
    assert raw["hit5_periods"] == 1
    assert raw["roi"] == 499.0
    assert raw["roi_without_hit5"] == -1.0


def test_hit_probabilities_5_matches_binomial_shape_for_equal_probs() -> None:
    dist = hit_probabilities_5([0.25, 0.25, 0.25, 0.25, 0.25])

    assert round(sum(dist.values()), 10) == 1.0
    assert round(dist[5], 8) == round(0.25**5, 8)
    assert round(dist[0], 8) == round(0.75**5, 8)


def test_parallel_policy_search_preserves_order_and_results() -> None:
    event_rows = {
        name: tuple(
            RankingEvent(str(2026001 + index), name, ranking, frozenset({1, 2, 3, 4, 5}))
            for index in range(2)
        )
        for name, ranking in rankings().items()
    }
    serial = build_policy_decisions(event_rows, config=Xuan5TicketPolicyConfig(), worker_count=1)
    parallel = build_policy_decisions(event_rows, config=Xuan5TicketPolicyConfig(), worker_count=2)

    assert parallel == serial
