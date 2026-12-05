from __future__ import annotations

from co_data_mingpan.evaluation.retrieval_memory import (
    RetrievalMemoryConfig,
    build_ret_v2_events,
    current_ret_v2_ranking,
    rank_score_vector,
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


def test_rank_score_vector_prefers_earlier_numbers():
    scores = rank_score_vector((9, 3, 1))

    assert scores[8] > scores[2] > scores[0]
    assert scores[79] == 0.0


def test_ret_v2_uses_only_prior_memories_for_events():
    events_by_name = {
        "gpt_data": (
            event("1", "gpt_data", ranking(1, 2, 3), {20}),
            event("2", "gpt_data", ranking(1, 2, 4), {21}),
            event("3", "gpt_data", ranking(1, 2, 5), {20}),
        ),
        "source_gate": (
            event("1", "source_gate", ranking(3, 2, 1), {20}),
            event("2", "source_gate", ranking(4, 2, 1), {21}),
            event("3", "source_gate", ranking(5, 2, 1), {20}),
        ),
    }
    config = RetrievalMemoryConfig(
        feature_models=("gpt_data", "source_gate"),
        min_history=1,
        memory_count=1,
        memory_weight=2.0,
        source_weight=0.0,
    )

    rows, decisions = build_ret_v2_events(events_by_name, config=config)

    assert [row.period for row in rows] == ["1", "2", "3"]
    assert decisions[0].memory_periods == ()
    assert set(decisions[1].memory_periods).issubset({"1"})
    assert set(decisions[2].memory_periods).issubset({"1", "2"})
    assert 20 in rows[1].ranked[:10]


def test_current_ret_v2_uses_all_labelled_history():
    events_by_name = {
        "gpt_data": (
            event("1", "gpt_data", ranking(1, 2, 3), {20}),
            event("2", "gpt_data", ranking(1, 2, 4), {21}),
        ),
        "source_gate": (
            event("1", "source_gate", ranking(3, 2, 1), {20}),
            event("2", "source_gate", ranking(4, 2, 1), {21}),
        ),
    }
    current = {"gpt_data": ranking(1, 2, 3), "source_gate": ranking(3, 2, 1)}
    config = RetrievalMemoryConfig(
        feature_models=("gpt_data", "source_gate"),
        memory_count=1,
        memory_weight=2.0,
        source_weight=0.0,
    )

    ranked, decision = current_ret_v2_ranking(events_by_name, current, config=config)

    assert decision.period == "current"
    assert decision.memory_periods
    assert 20 in ranked[:10]
