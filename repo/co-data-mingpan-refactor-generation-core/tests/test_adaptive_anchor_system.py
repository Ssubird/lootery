from co_data_mingpan.experiments.adaptive_anchor_system import (
    choose_slot,
    normalize_scores,
    zone_for,
)


def test_choose_slot_enforces_region_separation() -> None:
    assert choose_slot((10, 11, 13, 14, 20), (10,)) == 14


def test_normalize_scores_preserves_order() -> None:
    normalized = normalize_scores({1: 4.0, 2: 2.0, 3: 3.0})
    assert normalized[1] == 1.0
    assert normalized[2] == 0.0
    assert normalized[1] > normalized[3] > normalized[2]


def test_zone_for_uses_four_twenty_number_regions() -> None:
    assert [zone_for(number) for number in (1, 20, 21, 40, 41, 60, 61, 80)] == [0, 0, 1, 1, 2, 2, 3, 3]
