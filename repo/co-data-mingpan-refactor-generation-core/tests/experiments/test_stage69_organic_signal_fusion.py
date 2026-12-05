"""Tests for Stage69 organic signal fusion."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import organic_features as stage69
from co_data_mingpan.negative_pool_core import records as stage61


def test_score_norm_maps_constant_scores_to_zero() -> None:
    scores = {number: 1.0 for number in stage61.NUMBER_UNIVERSE}
    assert set(stage69._score_norm(scores).values()) == {0.0}


def test_organic_plan_preserves_original_top10() -> None:
    history = [
        stage61.Draw(period=str(index), numbers=frozenset({1, 2, 3, 4, 5}))
        for index in range(1, 8)
    ]
    row = _record("7")
    spec = stage69.OrganicSpec("organic_pair", 0.15, 1.0, 0.0, 0.0, 0.0, 16)
    cache = stage69.OrganicCache(history, {row.period: 6})
    plan = stage69._organic_plan(row, spec, cache)
    assert plan.ranking[:10] == row.state.positive[:10]


def test_run_writes_stage69_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9300 + index), "numbers": list(range(1, 21))}
        for index in range(1, 18)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9300 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(8, 18)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9318",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage69.run(stage69.Stage69Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage69_organic_signal_fusion"
    assert payload["forward"]["target_period"] == "9318"
    assert (tmp_path / "out" / "stage69_organic_signal_fusion_report.json").exists()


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
