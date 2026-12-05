"""Tests for Stage73 positive rerank optimizer."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage73_positive_rerank_optimizer import run as stage73


def test_insert_after10_keeps_prefix_and_pushes_blocked() -> None:
    row = _record("7")
    blocked = (30, 31)
    candidates = tuple(range(20, 0, -1))
    result = stage73._insert_after10(row, candidates, blocked)
    assert result[:10] == row.state.positive[:10]
    assert all(number in result[-2:] for number in blocked)


def test_rank_position_missing_is_81() -> None:
    assert stage73._rank_position((1, 2, 3), 9) == 81


def test_run_writes_stage73_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9700 + index), "numbers": list(range(1, 21))}
        for index in range(1, 40)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9700 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(10, 40)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9740",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage73.run(stage73.Stage73Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage73_positive_rerank_optimizer"
    assert payload["forward"]["target_period"] == "9740"
    assert (tmp_path / "out" / "stage73_positive_rerank_report.json").exists()


def _record(period: str) -> stage61.Record:
    top_k = ({"score": 1.0, "ticket": [number]} for number in range(1, 81))
    return stage61.Record(
        period=period,
        actual=frozenset(range(1, 21)),
        top_k=tuple(top_k),
        state=stage61._support_state(tuple({"score": 1.0, "ticket": [number]} for number in range(1, 81))),
        temporal=stage61.TemporalContext(
            previous_draw=frozenset({1, 2, 3}),
            recent5={number: 0 for number in stage61.NUMBER_UNIVERSE},
            recent30={number: 0 for number in stage61.NUMBER_UNIVERSE},
            gap={number: 1 for number in stage61.NUMBER_UNIVERSE},
        ),
    )
