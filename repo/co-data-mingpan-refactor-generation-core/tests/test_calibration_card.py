from __future__ import annotations

from co_data_mingpan.evaluation.calibration_card import (
    CalibrationCardConfig,
    build_calibrated_events,
    current_calibrated_ranking,
    rank_bin,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent


def ranking(*front: int) -> tuple[int, ...]:
    seen = set()
    values = []
    for number in [*front, *range(1, 81)]:
        if number not in seen:
            values.append(number)
            seen.add(number)
    return tuple(values)


def event(period: str, model: str, ranked: tuple[int, ...], actual: set[int]) -> RankingEvent:
    return RankingEvent(period=period, model=model, ranked=ranked, actual=frozenset(actual))


def test_rank_bin_boundaries():
    assert rank_bin(1) == "top5"
    assert rank_bin(5) == "top5"
    assert rank_bin(12) == "top12"
    assert rank_bin(20) == "top20"
    assert rank_bin(21) == "rest"
    assert rank_bin(None) == "rest"


def test_calibrated_events_keep_warmup_as_base():
    events = {
        "gpt_data": (
            event("1", "gpt_data", ranking(1, 2, 3), {1, 20}),
            event("2", "gpt_data", ranking(1, 2, 4), {1, 21}),
        ),
        "source_gate": (
            event("1", "source_gate", ranking(1, 5, 6), {1, 20}),
            event("2", "source_gate", ranking(1, 7, 8), {1, 21}),
        ),
        "mingpan_line": (
            event("1", "mingpan_line", ranking(1, 30, 31), {1, 20}),
            event("2", "mingpan_line", ranking(1, 32, 33), {1, 21}),
        ),
    }
    config = CalibrationCardConfig(min_history=2, calibration_window=2)

    rows, decisions = build_calibrated_events(events, config=config)

    assert rows[0].ranked == events["gpt_data"][0].ranked
    assert rows[1].ranked == events["gpt_data"][1].ranked
    assert decisions[1].trained_periods == 1


def test_current_calibrated_ranking_uses_current_mingpan_but_protects_front():
    events = {
        "gpt_data": (
            event("1", "gpt_data", ranking(1, 2, 3), {1, 20}),
            event("2", "gpt_data", ranking(1, 2, 4), {1, 21}),
        ),
        "source_gate": (
            event("1", "source_gate", ranking(1, 5, 6), {1, 20}),
            event("2", "source_gate", ranking(1, 7, 8), {1, 21}),
        ),
        "mingpan_line": (
            event("1", "mingpan_line", ranking(1, 30, 31), {1, 20}),
            event("2", "mingpan_line", ranking(1, 32, 33), {1, 21}),
        ),
    }
    current = {
        "gpt_data": ranking(2, 3, 4, 5, 6),
        "source_gate": ranking(2, 7, 8, 9, 10),
        "mingpan_line": ranking(80, 79, 78, 77, 76),
    }

    ranked, decision = current_calibrated_ranking(events, current)

    assert decision.period == "current"
    assert set(ranked[:5]) & {80, 79, 78, 77, 76} == set()
