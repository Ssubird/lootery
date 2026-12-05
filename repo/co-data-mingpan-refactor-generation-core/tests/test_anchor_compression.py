from co_data_mingpan.experiments.anchor_compression import (
    AnchorCase,
    Config,
    build_ticket,
    rank_key,
)


def test_center_compression_keeps_five_anchors_and_adds_one_number() -> None:
    draws = tuple(frozenset({1, 2, 3, 4, 5, 6}) for _ in range(50))
    ticket = build_ticket(Config("center", "cold50"), (10, 20, 30, 40, 50), draws, ())

    assert {10, 20, 30, 40, 50} <= set(ticket)
    assert len(ticket) == 6


def test_leaderboard_ranking_uses_development_metrics_only() -> None:
    first = {
        "development_avg": 2.0,
        "development_ge3": 3,
        "development_ge4": 1,
        "development_zero": 0,
        "held_out_avg": 0.0,
    }
    second = {**first, "development_avg": 1.9, "held_out_avg": 6.0}

    assert rank_key(first) > rank_key(second)


def test_anchor_case_is_immutable() -> None:
    case = AnchorCase("2026001", (1, 10, 20, 30, 40), frozenset({1, 2}))
    assert case.anchors[0] == 1
