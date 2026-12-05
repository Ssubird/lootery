from co_data_mingpan.experiments.ssq_region_transfer import (
    Draw,
    frequency_rank,
    hypergeometric_z,
    summarize,
    zone_pattern,
    zone_pattern_predictions,
)


def test_red_frequency_rank_uses_only_supplied_history() -> None:
    history = (
        Draw("1", frozenset({1, 2, 3, 4, 5, 6}), 1),
        Draw("2", frozenset({1, 7, 8, 9, 10, 11}), 2),
    )
    ranking = frequency_rank(history, tuple(range(1, 34)), 30, reverse=True, field="red")
    assert ranking[0] == 1
    assert set(ranking) == set(range(1, 34))


def test_zone_patterns_sum_to_six() -> None:
    draws = tuple(Draw(str(index), frozenset({1, 2, 12, 13, 23, 24}), 1) for index in range(250))
    predictions = zone_pattern_predictions(draws)
    assert zone_pattern(draws[-1].red) == (2, 2, 2)
    assert all(sum(pattern) == 6 for pattern in predictions.values())


def test_random_z_is_zero_at_hypergeometric_expectation() -> None:
    metrics = summarize([2] * 100)
    assert hypergeometric_z(metrics, 11) == 0.0
