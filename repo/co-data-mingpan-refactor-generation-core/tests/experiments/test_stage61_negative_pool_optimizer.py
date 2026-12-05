"""Tests for Stage61 negative-pool optimizer."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import records as stage61


def test_temporal_context_uses_only_previous_draws() -> None:
    rows = [
        stage61.Draw("1", frozenset({1, 2, 3})),
        stage61.Draw("2", frozenset({2, 4, 6})),
        stage61.Draw("3", frozenset({8, 10, 12})),
    ]
    context = stage61._temporal_context("3", rows)
    assert context.previous_draw == frozenset({2, 4, 6})
    assert context.recent5[8] == 0
    assert context.recent5[2] == 2


def test_last_draw_weight_can_prioritize_repeats_as_negative_candidates() -> None:
    top_k = [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}]
    state = stage61._support_state(top_k)
    row = stage61.Record(
        period="2",
        actual=frozenset(),
        top_k=tuple(top_k),
        state=state,
        temporal=stage61.TemporalContext(
            previous_draw=frozenset({10, 11, 12}),
            recent5={number: 0 for number in stage61.NUMBER_UNIVERSE},
            recent30={number: 0 for number in stage61.NUMBER_UNIVERSE},
            gap={number: 1 for number in stage61.NUMBER_UNIVERSE},
        ),
    )
    pool = stage61._score_pool(row, 3, (1.0, 0.0, 0.0, 0.0))
    assert set(pool) == {10, 11, 12}


def test_run_writes_stage61_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(4000 + idx), "numbers": list(range(1, 21))}
        for idx in range(1, 10)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(4000 + idx),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for idx in range(2, 10)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "4010",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    config = stage61.Stage61Config(
        history_path=history,
        stage39_report_path=stage39,
        live_forecast_path=live,
        output_dir=tmp_path / "out",
    )
    payload = stage61.run(config)
    assert payload["stage"] == "stage61_negative_pool_optimizer"
    assert payload["forward"]["target_period"] == "4010"
    assert (tmp_path / "out" / "stage61_negative_pool_report.json").exists()
    assert (tmp_path / "out" / "stage61_negative_pool_summary.md").exists()
