"""Tests for Stage65 shape cluster optimizer."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage65_shape_cluster_optimizer import run as stage65


def test_clusters_merge_values_inside_gap() -> None:
    clusters = stage65._clusters([1, 2, 5, 9, 10, 12], gap=2)
    assert clusters == [(1, 2, 2), (5, 5, 1), (9, 12, 3)]


def test_after_top_builder_preserves_original_top10() -> None:
    top_k = ({"score": 1.0, "ticket": [1, 2, 3, 4, 5]},)
    row = stage61.Record(
        period="1",
        actual=frozenset(),
        top_k=top_k,
        state=stage61._support_state(top_k),
        temporal=stage61.TemporalContext(
            previous_draw=frozenset({10, 11, 12}),
            recent5={number: 0 for number in stage61.NUMBER_UNIVERSE},
            recent30={number: 0 for number in stage61.NUMBER_UNIVERSE},
            gap={number: 1 for number in stage61.NUMBER_UNIVERSE},
        ),
    )
    selector = stage65.CandidateSelector("s", "test", lambda i, r, c: (80, 79, 78))
    cache = stage65.SignalCache([], {"1": 0})
    plan = stage65._after_top_builder(selector)(0, row, cache)
    assert plan.ranking[:10] == row.state.positive[:10]
    assert plan.ranking[10:13] == (80, 79, 78)


def test_run_writes_stage65_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(8000 + idx), "numbers": list(range(1, 21))}
        for idx in range(1, 12)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(8000 + idx),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for idx in range(2, 12)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "8012",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage65.run(stage65.Stage65Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage65_shape_cluster_optimizer"
    assert payload["forward"]["target_period"] == "8012"
    assert (tmp_path / "out" / "stage65_shape_cluster_report.json").exists()
