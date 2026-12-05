"""Tests for Stage64 zone rebound and shape signals."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage64_zone_shape_signals import run as stage64


def test_shape_features_detect_repeat_and_diagonal() -> None:
    features = dict(stage64._shape_features(frozenset({10, 12, 21}), 11))
    assert features["repeat"] == 0
    assert features["diag1"] == 1
    assert features["near2"] == 1
    assert features["zone_cluster"] == 1


def test_zone_candidates_use_cold_previous_zones_only() -> None:
    rows = [
        stage61.Draw("1", frozenset({1, 2, 11})),
        stage61.Draw("2", frozenset({5, 6, 16, 17})),
        stage61.Draw("3", frozenset({7, 8, 18, 19})),
    ]
    cache = stage64.SignalCache(rows, {"3": 2})
    row = stage61.Record(
        period="3",
        actual=frozenset({7, 8, 18, 19}),
        top_k=({"score": 1.0, "ticket": [1, 2, 3, 4, 5]},),
        state=stage61._support_state(({"score": 1.0, "ticket": [1, 2, 3, 4, 5]},)),
        temporal=stage61.TemporalContext(
            previous_draw=frozenset({5, 6, 16, 17}),
            recent5={number: 0 for number in stage61.NUMBER_UNIVERSE},
            recent30={number: 0 for number in stage61.NUMBER_UNIVERSE},
            gap={number: 1 for number in stage61.NUMBER_UNIVERSE},
        ),
    )
    candidates = stage64._zone_candidates(2, row, cache, top_per_zone=1)
    assert all(number > 20 for number in candidates)


def test_run_writes_stage64_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(7000 + idx), "numbers": list(range(1, 21))}
        for idx in range(1, 10)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(7000 + idx),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for idx in range(2, 10)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "7010",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage64.run(stage64.Stage64Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage64_zone_shape_signals"
    assert payload["forward"]["target_period"] == "7010"
    assert (tmp_path / "out" / "stage64_zone_shape_report.json").exists()
