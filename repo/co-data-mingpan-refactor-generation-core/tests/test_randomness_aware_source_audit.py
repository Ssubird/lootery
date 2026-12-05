import random

import pytest

from co_data_mingpan.evaluation.run_guard import FalsifiedSignalError
from co_data_mingpan.experiments.randomness_aware_source_audit import (
    benjamini_hochberg,
    block_indices,
    hit_audit,
    run,
)


def test_run_is_blocked_before_loading_sources(tmp_path) -> None:
    with pytest.raises(FalsifiedSignalError, match="dynamic_source_weighting"):
        run(tmp_path / "blocked.json")


def test_hit_audit_matches_null_expectation() -> None:
    audit = hit_audit((3, 3, 3, 3))
    assert audit["mean_excess"] == 0.0
    assert audit["p_one_sided"] == 0.5


def test_benjamini_hochberg_is_monotone_in_p_value() -> None:
    adjusted = benjamini_hochberg({"a": 0.01, "b": 0.03, "c": 0.8})
    assert adjusted["a"] <= adjusted["b"] <= adjusted["c"]


def test_block_indices_preserves_requested_length() -> None:
    indices = block_indices(25, random.Random(3))
    assert len(indices) == 25
    assert all(0 <= value < 25 for value in indices)
