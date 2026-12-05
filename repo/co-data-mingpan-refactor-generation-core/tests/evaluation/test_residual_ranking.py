import pytest

from co_data_mingpan.evaluation.residual_ranking import (
    ResidualAdapterConfig,
    empty_residual_state,
    update_residual_state,
    valid_full_ranking,
)


def test_valid_full_ranking_deduplicates_and_completes_domain() -> None:
    ranking = valid_full_ranking([3, 1, 3])
    assert ranking[:3] == (3, 1, 2)
    assert len(ranking) == 80
    assert set(ranking) == set(range(1, 81))


def test_valid_full_ranking_rejects_out_of_range_number() -> None:
    with pytest.raises(ValueError, match="out of range"):
        valid_full_ranking([81])


def test_residual_state_records_misses_false_positives_and_hits() -> None:
    updated = update_residual_state(
        [1, 2],
        frozenset({2, 3}),
        empty_residual_state(),
        ResidualAdapterConfig(top_k=2, decay=0.5),
    )
    assert updated.under_score[3] == 0.5
    assert updated.over_score[1] == 0.5
    assert updated.hit_score[2] == 0.5
