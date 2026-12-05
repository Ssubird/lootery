from __future__ import annotations

from co_data_mingpan.evaluation.multi_play_policy import (
    KIND_DANTUO_FRONT,
    KIND_FUSHI_FRONT_POOL,
    KIND_SINGLE_POSITIONS,
    MultiPlayStrategy,
    build_strategy_tickets,
    evaluate_multi_play,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent


def test_fushi_strategy_expands_pool_combinations() -> None:
    strategy = MultiPlayStrategy("pool5", "xuan3", KIND_FUSHI_FRONT_POOL, pool_size=5)
    tickets = build_strategy_tickets(strategy, tuple(range(1, 21)))
    assert len(tickets) == 10
    assert tickets[0] == (1, 2, 3)
    assert tickets[-1] == (3, 4, 5)


def test_dantuo_strategy_expands_front_dan_tuo() -> None:
    strategy = MultiPlayStrategy("dan2_tuo5", "xuan4", KIND_DANTUO_FRONT, dan_count=2, tuo_count=5)
    tickets = build_strategy_tickets(strategy, tuple(range(1, 21)))
    assert len(tickets) == 10
    assert all(ticket[:2] == (1, 2) for ticket in tickets)


def test_single_position_strategy_uses_non_front_positions() -> None:
    strategy = MultiPlayStrategy("spread", "xuan5", KIND_SINGLE_POSITIONS, positions=(0, 1, 4, 7, 11))
    tickets = build_strategy_tickets(strategy, tuple(range(1, 21)))
    assert tickets == ((1, 2, 5, 8, 12),)


def test_evaluate_multi_play_reports_top_prize_dependency() -> None:
    event = RankingEvent("2026001", "gpt_data", tuple(range(1, 81)), frozenset({1, 2, 3, 4, 5}))
    strategies = (MultiPlayStrategy("top5", "xuan5", KIND_SINGLE_POSITIONS, positions=(0, 1, 2, 3, 4)),)

    report = evaluate_multi_play((event,), strategies, multiplier=1)

    summary = report["summary"]["top5"]
    assert summary["roi"] == 499.0
    assert summary["roi_without_top_prize"] == -1.0
    assert summary["top_prize_periods"] == 1
