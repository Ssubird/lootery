from co_data_mingpan.experiments.adaptive_anchor_validation import (
    band_union,
    paired_test,
    spread_select,
)


def test_spread_select_keeps_four_number_spacing() -> None:
    assert spread_select((10, 11, 13, 14, 20), 3) == (10, 14, 20)


def test_band_union_clips_number_boundaries() -> None:
    assert band_union((1, 80)) == {1, 2, 79, 80}


def test_paired_test_reports_direction() -> None:
    result = paired_test((2, 3, 1), (1, 2, 1), simulations=100)
    assert result["delta"] > 0
    assert (result["wins"], result["ties"], result["losses"]) == (2, 1, 0)
