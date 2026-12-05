"""Tests for Stage75 swap budget optimizer."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage75_swap_budget_optimizer import run as stage75


def test_insert_after10_honors_insert_count() -> None:
    row = _record("7")
    candidates = tuple(range(80, 0, -1))
    result = stage75._insert_after10(row, candidates, (70, 71), insert_count=4)
    assert result[:10] == row.state.positive[:10]
    assert len([number for number in result[10:14] if number > 70]) == 4


def test_parse_plan_name() -> None:
    assert stage75._parse_plan_name("pairwise_insert12") == ("pairwise", 12)


def test_run_writes_stage75_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9900 + index), "numbers": list(range(1, 21))}
        for index in range(1, 42)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9900 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(10, 42)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9942",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage75.run(stage75.Stage75Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage75_swap_budget_optimizer"
    assert payload["forward"]["target_period"] == "9942"
    assert (tmp_path / "out" / "stage75_swap_budget_report.json").exists()


def _record(period: str) -> stage61.Record:
    top_k = tuple({"score": 1.0, "ticket": [number]} for number in range(1, 81))
    return stage61.Record(
        period=period,
        actual=frozenset(range(1, 21)),
        top_k=top_k,
        state=stage61._support_state(top_k),
        temporal=stage61.TemporalContext(
            previous_draw=frozenset({1, 2, 3}),
            recent5={number: 0 for number in stage61.NUMBER_UNIVERSE},
            recent30={number: 0 for number in stage61.NUMBER_UNIVERSE},
            gap={number: 1 for number in stage61.NUMBER_UNIVERSE},
        ),
    )
