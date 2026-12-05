"""Tests for Stage63 negative wheeling integration."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage62_negative_risk_model import run as stage62
from experiments.stage63_negative_wheeling_integration import run as stage63


def test_pruned_builder_moves_negative_pool_out_of_top_prefix() -> None:
    top_k = ({"score": 1.0, "ticket": [1, 2, 3, 4, 5]},)
    row = stage61.Record(
        period="2",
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
    selector = stage62._selector_by_name(stage62._selectors(), "anti10_raw")
    plan = stage63._pruned_builder(selector)(0, row, [row], stage62.RiskCache([row]))
    assert set(plan.negative_pool).isdisjoint(set(plan.ranking[:20]))


def test_dan_wheel_2dan10tuo_builds_buyable_tickets() -> None:
    plan = stage63.Plan("p", "test", tuple(range(1, 81)), tuple(range(1, 41)), ())
    tickets = stage63._dan_wheel_2dan10tuo(plan)
    assert tickets
    assert all(len(ticket) == 5 for ticket in tickets)
    assert all({1, 2} <= set(ticket) for ticket in tickets)


def test_run_writes_stage63_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(6000 + idx), "numbers": list(range(1, 21))}
        for idx in range(1, 10)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(6000 + idx),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for idx in range(2, 10)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "6010",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage63.run(stage63.Stage63Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage63_negative_wheeling_integration"
    assert payload["forward"]["target_period"] == "6010"
    assert (tmp_path / "out" / "stage63_negative_wheeling_report.json").exists()
