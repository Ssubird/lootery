from __future__ import annotations

from co_data_mingpan.evaluation.expanded_ticket_pool import (
    CandidatePoolConfig,
    build_period_candidate_pool,
)
from co_data_mingpan.evaluation.ticket_pattern_mining import build_co_occurrence_tables


def draw(offset: int) -> list[int]:
    return [((offset + idx) % 80) + 1 for idx in range(20)]


def make_tables():
    history = [[1, 2, 3, 4, 5, *range(21, 36)] for _ in range(70)]
    history.extend(draw(idx) for idx in range(20))
    return build_co_occurrence_tables(history, triple_top_k=0, hot_pair_threshold_lift=1.05)


def test_pool_size_bounded_and_reproducible():
    config = CandidatePoolConfig()
    kwargs = dict(
        period="2025500",
        residual_aug_top20=range(11, 31),
        source_gate_top20=range(21, 41),
        past_hit4plus_tickets=[(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)],
        pattern_tables=make_tables(),
        config=config,
    )

    p1 = build_period_candidate_pool(**kwargs)
    p2 = build_period_candidate_pool(**kwargs)

    assert 50 <= len(p1) <= 110
    assert [candidate.ticket for candidate in p1] == [candidate.ticket for candidate in p2]


def test_pair_lift_layer_uses_tables():
    pool = build_period_candidate_pool(
        period="2025501",
        residual_aug_top20=range(1, 21),
        source_gate_top20=range(1, 21),
        past_hit4plus_tickets=[],
        pattern_tables=make_tables(),
        config=CandidatePoolConfig(
            layer_residual_aug=0,
            layer_source_gate=0,
            layer_cadence=0,
            layer_pair_lift=5,
            layer_hub_anchored=0,
        ),
    )

    assert pool
    assert {candidate.source_layer for candidate in pool} == {"pair_lift"}


def test_blocked_numbers_excludes_tickets():
    kwargs = dict(
        period="2025502",
        residual_aug_top20=range(11, 31),
        source_gate_top20=range(21, 41),
        past_hit4plus_tickets=[(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)],
        pattern_tables=make_tables(),
        config=CandidatePoolConfig(),
    )
    full = build_period_candidate_pool(**kwargs)
    gated = build_period_candidate_pool(**kwargs, blocked_numbers=[7])

    assert len(gated) < len(full)
    assert all(7 not in candidate.ticket for candidate in gated)
    assert build_period_candidate_pool(**kwargs, blocked_numbers=[]) == full
