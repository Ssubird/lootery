from pathlib import Path

from co_data_mingpan.evaluation.ranking_cache import (
    read_ranking_candidate_cache,
    write_ranking_candidate_cache,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent


def test_ranking_candidate_cache_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "candidates.json"
    event = RankingEvent("2026001", "gpt_data", (3, 2, 1), frozenset({1, 4}))
    write_ranking_candidate_cache(
        path,
        {"gpt_data": (event,)},
        {"gpt_data": (5, 6, 7)},
        {"candidate_mode": "fast_gpt_sources"},
    )

    cache = read_ranking_candidate_cache(path)

    assert cache.events_by_name == {"gpt_data": (event,)}
    assert cache.current_by_name == {"gpt_data": (5, 6, 7)}
    assert cache.metadata["candidate_mode"] == "fast_gpt_sources"
