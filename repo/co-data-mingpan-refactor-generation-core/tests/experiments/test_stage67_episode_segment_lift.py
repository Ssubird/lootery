"""Tests for Stage67 episode segment lift."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import episode_lift as stage67
from co_data_mingpan.negative_pool_core import records as stage61


def test_pair_lift_scores_rank_conditioned_target() -> None:
    history = [
        stage61.Draw(period="1", numbers=frozenset({1, 2, 3, 4, 5})),
        stage61.Draw(period="2", numbers=frozenset({10, 11, 12, 13, 14})),
        stage61.Draw(period="3", numbers=frozenset({1, 6, 7, 8, 9})),
        stage61.Draw(period="4", numbers=frozenset({10, 15, 16, 17, 18})),
    ]
    spec = stage67.EpisodeSpec("pair_lift_w4", "pair_lift", 4, 5)
    scores = stage67._scores_for_spec(history, end_index=4, previous=frozenset({1}), spec=spec)
    assert max(scores, key=scores.get) == 10


def test_episode_plan_preserves_original_top10() -> None:
    history = [
        stage61.Draw(period=str(index), numbers=frozenset({1, 2, 3, 4, 5}))
        for index in range(1, 8)
    ]
    row = _record("7")
    spec = stage67.EpisodeSpec("pair_lift_w4", "pair_lift", 4, 5)
    cache = stage67.EpisodeCache(history, {row.period: 6})
    plan = stage67._episode_plan(row, spec, cache)
    assert plan.ranking[:10] == row.state.positive[:10]


def test_run_writes_stage67_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9100 + index), "numbers": list(range(1, 21))}
        for index in range(1, 18)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9100 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(8, 18)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9118",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage67.run(stage67.Stage67Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage67_episode_segment_lift"
    assert payload["forward"]["target_period"] == "9118"
    assert (tmp_path / "out" / "stage67_episode_segment_report.json").exists()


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
