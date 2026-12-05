"""Tests for Stage62 negative risk model."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage62_negative_risk_model import run as stage62


def _record(period: str, actual: set[int], previous: set[int]) -> stage61.Record:
    top_k = ({"score": 1.0, "ticket": [1, 2, 3, 4, 5]},)
    return stage61.Record(
        period=period,
        actual=frozenset(actual),
        top_k=top_k,
        state=stage61._support_state(top_k),
        temporal=stage61.TemporalContext(
            previous_draw=frozenset(previous),
            recent5={number: 0 for number in stage61.NUMBER_UNIVERSE},
            recent30={number: 0 for number in stage61.NUMBER_UNIVERSE},
            gap={number: 1 for number in stage61.NUMBER_UNIVERSE},
        ),
    )


def test_risk_cache_uses_records_before_index_only() -> None:
    records = [_record("1", {10}, {1}), _record("2", {20}, {10})]
    cache = stage62.RiskCache(records)
    stats, prior = cache.stats(index=1, window=None)
    assert prior == 0.0125
    assert stats[("last", 1)] == [0, 1]


def test_risk_selector_returns_requested_pool_size() -> None:
    records = [_record("1", {10}, {1}), _record("2", {20}, {10})]
    selector = stage62._risk_selector(pool_size=10, window=None, alpha=20.0)
    pool = selector.build(1, records[1], records, stage62.RiskCache(records))
    assert len(pool) == 10
    assert len(set(pool)) == 10


def test_run_writes_stage62_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(5000 + idx), "numbers": list(range(1, 21))}
        for idx in range(1, 10)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(5000 + idx),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for idx in range(2, 10)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "5010",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage62.run(stage62.Stage62Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage62_negative_risk_model"
    assert payload["forward"]["target_period"] == "5010"
    assert (tmp_path / "out" / "stage62_negative_risk_model_report.json").exists()
