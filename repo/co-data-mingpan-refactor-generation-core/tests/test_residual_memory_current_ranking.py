"""Regression tests pinning the residual-memory base-ranking contract.

Historical bug: when the prediction input was absent, ``current_base_ranking``
silently returned the natural order ``1..80`` — so the whole residual
augmentation ran on number-magnitude order and discarded every bit of upstream
scorer signal, with no error. These tests lock in the replacement behaviour:
the base comes only from the base-events candidate cache, and a missing candidate
raises instead of falling back.
"""

from __future__ import annotations

import pytest
from pathlib import Path

from co_data_mingpan.evaluation.ranking_cache import write_ranking_candidate_cache
from co_data_mingpan.evaluation.residual_ranking import valid_full_ranking
from experiments.residual_memory_producer import run as residual_memory


def _write_cache(path: Path, current_by_name: dict[str, list[int]]) -> None:
    write_ranking_candidate_cache(
        path,
        events_by_name={},
        current_by_name=current_by_name,
        metadata={"source": "test"},
    )


def test_current_base_ranking_reads_named_candidate(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    model_ranking = [14, 32, 71, 42, 13]  # deliberately NOT natural order
    _write_cache(cache, {"gpt_data": model_ranking, "other": [80, 79]})

    result = residual_memory.current_base_ranking(cache, "gpt_data")

    assert result[:5] == model_ranking  # model order preserved, not magnitude order
    assert tuple(result) == valid_full_ranking(model_ranking)  # padded to full 80
    assert result[:5] != [1, 2, 3, 4, 5]  # the old silent fallback


def test_current_base_ranking_raises_on_missing_candidate(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    _write_cache(cache, {"gpt_data": [5, 6, 7]})

    with pytest.raises(KeyError, match="ghost"):
        residual_memory.current_base_ranking(cache, "ghost")


def test_current_base_ranking_error_lists_available_candidates(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    _write_cache(cache, {"a": [1, 2], "b": [3, 4]})

    with pytest.raises(KeyError) as excinfo:
        residual_memory.current_base_ranking(cache, "ghost")

    assert "'a'" in str(excinfo.value)
    assert "'b'" in str(excinfo.value)


def test_current_base_ranking_raises_on_empty_ranking(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    _write_cache(cache, {"gpt_data": []})

    with pytest.raises(KeyError, match="gpt_data"):
        residual_memory.current_base_ranking(cache, "gpt_data")


def test_current_base_ranking_rejects_out_of_range(tmp_path: Path) -> None:
    cache = tmp_path / "cache.json"
    _write_cache(cache, {"gpt_data": [1, 2, 999]})

    with pytest.raises(ValueError, match="out of range"):
        residual_memory.current_base_ranking(cache, "gpt_data")


def test_sha256_file_is_stable_and_requires_input(tmp_path: Path) -> None:
    cache = tmp_path / "ranking_candidate_cache.json"
    cache.write_bytes(b"candidate-cache")

    assert residual_memory.sha256_file(cache) == (
        "4621bb2710a78331ab8980b9ed5c5ecdb3f621e265f09aba0c1ef221c1d28ce5"
    )
    with pytest.raises(FileNotFoundError):
        residual_memory.sha256_file(tmp_path / "missing.json")
