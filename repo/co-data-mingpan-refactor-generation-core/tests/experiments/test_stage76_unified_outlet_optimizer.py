"""Tests for Stage76 unified outlet optimizer."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.stage76_unified_outlet_optimizer import run as stage76


def test_buy_component_uses_delta_against_baseline() -> None:
    buy = {"avg_best_hits": 3.2, "hit4plus_rate": 0.5, "hit5plus_count": 3, "period_count": 10}
    baseline = {"avg_best_hits": 3.0, "hit4plus_rate": 0.4, "hit5plus_count": 2, "period_count": 10}
    assert stage76._buy_component(buy, baseline) > 0


def test_purchase_payload_builds_tickets() -> None:
    payload = stage76._purchase_payload("xuan5_wheel10_bao4", tuple(range(1, 81)))
    assert payload["ticket_count"] > 0
    assert payload["tickets_sample"]


def test_run_writes_stage76_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(10000 + index), "numbers": list(range(1, 21))}
        for index in range(1, 42)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(10000 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(10, 42)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "10042",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage76.run(stage76.Stage76Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage76_unified_outlet_optimizer"
    assert payload["forward"]["target_period"] == "10042"
    assert (tmp_path / "out" / "stage76_unified_outlet_report.json").exists()
