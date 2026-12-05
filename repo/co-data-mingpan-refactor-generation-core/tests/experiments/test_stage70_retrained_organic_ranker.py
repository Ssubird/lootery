"""Tests for Stage70 retrained organic ranker."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage70_retrained_organic_ranker import run as stage70


def test_feature_names_match_feature_row_length() -> None:
    history = [
        stage61.Draw(period=str(index), numbers=frozenset({1, 2, 3, 4, 5}))
        for index in range(1, 8)
    ]
    row = _record("7")
    cache = stage70.stage69.OrganicCache(history, {row.period: 6})
    features = stage70._feature_row(row, cache, index=6, number=1)
    assert len(features) == len(stage70._feature_names())


def test_after_top10_ranking_preserves_prefix() -> None:
    row = _record("7")
    scores = {number: float(number) for number in stage61.NUMBER_UNIVERSE}
    ranking = stage70._after_top10_ranking(row, scores)
    assert ranking[:10] == row.state.positive[:10]


def test_run_writes_stage70_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9400 + index), "numbers": list(range(1, 21))}
        for index in range(1, 22)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9400 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(8, 22)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9422",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage70.run(stage70.Stage70Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage70_retrained_organic_ranker"
    assert payload["forward"]["target_period"] == "9422"
    assert (tmp_path / "out" / "stage70_retrained_organic_ranker_report.json").exists()


def _record(period: str) -> stage61.Record:
    top_k = ({"score": 1.0, "ticket": [1, 2, 3, 4, 5]},)
    return stage61.Record(
        period=period,
        actual=frozenset({1, 2, 3, 4, 5}),
        top_k=top_k,
        state=stage61._support_state(top_k),
        temporal=stage61.TemporalContext(
            previous_draw=frozenset({1, 2, 3}),
            recent5={number: 0 for number in stage61.NUMBER_UNIVERSE},
            recent30={number: 0 for number in stage61.NUMBER_UNIVERSE},
            gap={number: 1 for number in stage61.NUMBER_UNIVERSE},
        ),
    )
