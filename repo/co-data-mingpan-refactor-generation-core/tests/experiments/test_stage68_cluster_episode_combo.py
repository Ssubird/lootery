"""Tests for Stage68 cluster episode combo."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import cluster_episode as stage68
from co_data_mingpan.negative_pool_core import records as stage61


def test_cluster_events_bucket_adjacent_groups() -> None:
    events = stage68._cluster_events(frozenset({1, 2, 3, 20, 30, 31}), gap=1)
    assert "g1_z0_group_narrow" in events
    assert "g1_z1_pair_narrow" in events


def test_combo_plan_preserves_original_top10() -> None:
    history = [
        stage61.Draw(period=str(index), numbers=frozenset({1, 2, 3, 4, 5}))
        for index in range(1, 8)
    ]
    row = _record("7")
    spec = stage68.ComboSpec("cluster_event_gap1_w240", "cluster_event", 4, 1, 5)
    cache = stage68.ComboCache(history, {row.period: 6})
    plan = stage68._combo_plan(row, spec, cache)
    assert plan.ranking[:10] == row.state.positive[:10]


def test_run_writes_stage68_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9200 + index), "numbers": list(range(1, 21))}
        for index in range(1, 18)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9200 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(8, 18)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9218",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage68.run(stage68.Stage68Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage68_cluster_episode_combo"
    assert payload["forward"]["target_period"] == "9218"
    assert (tmp_path / "out" / "stage68_cluster_episode_combo_report.json").exists()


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
