from co_data_mingpan.experiments.anchor_feature_ablation import COLD_KEYS, feature_sets, without_prefix


def test_feature_sets_are_nonempty_and_distinct() -> None:
    variants = feature_sets()
    assert all(variants.values())
    assert len(variants["no_cold"]) < len(variants["full"])
    assert not COLD_KEYS.intersection(variants["no_cold"])
    assert set(variants["line_only"]) < set(variants["line_plus_cold"])


def test_without_prefix_removes_only_matching_keys() -> None:
    assert without_prefix(("a", "s52_x", "b"), "s52_") == ("a", "b")
