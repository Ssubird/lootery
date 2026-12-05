"""Tests for Stage60 big-negative architecture experiment."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.stage60_big_negative_architecture import run as stage60


def _state() -> stage60.SupportState:
    support = {number: float(100 - number) for number in stage60.NUMBER_UNIVERSE}
    count = {number: 1 for number in stage60.NUMBER_UNIVERSE}
    positive = tuple(sorted(stage60.NUMBER_UNIVERSE, key=lambda number: (-support[number], number)))
    anti = tuple(reversed(positive))
    return stage60.SupportState(positive=positive, anti=anti, support=support, count=count)


def test_inside_big_negative_is_drawn_from_seed_pool() -> None:
    state = _state()
    plan = stage60._negative_plan(state=state, name="inside_big_neg12", mode="inside_big", per_zone=3)
    assert len(plan.negative_pool) == 6
    assert set(plan.negative_pool) <= set(state.positive[: stage60.BIG_POOL_SIZE])
    assert set(plan.negative_pool).isdisjoint(set(plan.big_pool))


def test_chunk_tickets_builds_buyable_singles() -> None:
    tickets = stage60._chunk_tickets(tuple(range(1, 41)), width=5, chunks=8)
    assert len(tickets) == 8
    assert tickets[0] == (1, 2, 3, 4, 5)
    assert tickets[-1] == (36, 37, 38, 39, 40)


def test_run_writes_stage60_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(3000 + idx), "numbers": list(range(1, 21))}
        for idx in range(1, 9)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(3000 + idx),
                "top_k": [
                    {"score": 1.0, "ticket": [1, 2, 3, 4, 5]},
                    {"score": 0.8, "ticket": [6, 7, 8, 9, 10]},
                    {"score": 0.6, "ticket": [11, 12, 13, 14, 15]},
                    {"score": 0.4, "ticket": [16, 17, 18, 19, 20]},
                ],
            }
            for idx in range(1, 9)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "3009",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    config = stage60.Stage60Config(
        history_path=history,
        stage39_report_path=stage39,
        live_forecast_path=live,
        output_dir=tmp_path / "out",
    )
    payload = stage60.run(config)
    assert payload["stage"] == "stage60_big_negative_architecture"
    assert payload["forward"]["target_period"] == "3009"
    assert (tmp_path / "out" / "stage60_big_negative_architecture_report.json").exists()
    assert (tmp_path / "out" / "stage60_big_negative_architecture_summary.md").exists()
