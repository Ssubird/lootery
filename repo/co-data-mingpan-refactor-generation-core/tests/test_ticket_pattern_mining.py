from __future__ import annotations

from co_data_mingpan.evaluation.ticket_pattern_mining import (
    build_co_occurrence_tables,
    ticket_pattern_features,
)


def draw(offset: int) -> list[int]:
    return [((offset + idx) % 80) + 1 for idx in range(20)]


def test_pair_lift_and_hub_features_are_computed():
    history = []
    for _ in range(80):
        history.append([1, 2, *range(3, 21)])
    for idx in range(20):
        history.append(draw(idx + 20))

    tables = build_co_occurrence_tables(history, triple_top_k=10, hot_pair_threshold_lift=1.05)
    features = ticket_pattern_features((1, 2, 3, 4, 5), tables=tables)

    assert tables.pair_lift(1, 2) > 1.05
    assert tables.hub_score[1] > 0
    assert set(features) == {
        "pair_strength_sum",
        "pair_strength_max",
        "pair_strength_min",
        "pair_strength_range",
        "triple_strength_top",
        "hub_top20_count",
        "hub_score_sum",
        "pattern_repeat_jaccard_max",
    }


def test_pattern_repeat_jaccard_uses_past_tickets():
    history = [draw(idx) for idx in range(60)]
    tables = build_co_occurrence_tables(history, triple_top_k=0)

    features = ticket_pattern_features(
        (1, 2, 3, 4, 5),
        tables=tables,
        last60_hit4plus_tickets=((1, 2, 3, 4, 9),),
    )

    assert features["pattern_repeat_jaccard_max"] == 4 / 6
