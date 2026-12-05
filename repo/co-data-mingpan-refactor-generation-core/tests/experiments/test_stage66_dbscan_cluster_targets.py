"""Tests for Stage66 DBSCAN cluster targets."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import cluster_targets as stage66
from co_data_mingpan.negative_pool_core import records as stage61


def test_dbscan_scores_project_recent_diagonal_cluster() -> None:
    history = [
        stage61.Draw(period=str(100 + index), numbers=frozenset({20 + index, 21 + index}))
        for index in range(10)
    ]
    spec = stage66.DbscanSpec("t", 8, 2.0, 0.75, 1.10, 3, 1.0, 2, 8, 2.5)
    scores, diagnostics = stage66._dbscan_scores(history, end_index=10, spec=spec)
    assert diagnostics["cluster_count"] >= 1
    assert scores
    assert max(scores, key=scores.get) in range(27, 33)


def test_cluster_plan_preserves_original_top10() -> None:
    row = _record("109")
    history = [
        stage61.Draw(period=str(100 + index), numbers=frozenset({20 + index, 21 + index}))
        for index in range(10)
    ]
    spec = stage66.DbscanSpec("t", 8, 2.0, 0.75, 1.10, 3, 1.0, 2, 8, 2.5)
    cache = stage66.ClusterCache(history, {row.period: 9})
    plan = stage66._cluster_plan(row, spec, cache)
    assert plan.ranking[:10] == row.state.positive[:10]


def test_run_writes_stage66_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9000 + index), "numbers": list(range(1, 21))}
        for index in range(1, 18)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9000 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(8, 18)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9018",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage66.run(stage66.Stage66Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage66_dbscan_cluster_targets"
    assert payload["forward"]["target_period"] == "9018"
    assert (tmp_path / "out" / "stage66_dbscan_cluster_report.json").exists()


def _record(period: str) -> stage61.Record:
    top_k = ({"score": 1.0, "ticket": [1, 2, 3, 4, 5]},)
    return stage61.Record(
        period=period,
        actual=frozenset({1, 2, 3, 4, 5}),
        top_k=top_k,
        state=stage61._support_state(top_k),
        temporal=stage61.TemporalContext(
            previous_draw=frozenset({18, 19, 20}),
            recent5={number: 0 for number in stage61.NUMBER_UNIVERSE},
            recent30={number: 0 for number in stage61.NUMBER_UNIVERSE},
            gap={number: 1 for number in stage61.NUMBER_UNIVERSE},
        ),
    )
