"""Tests for Stage71 architecture source enrichment."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import records as stage61
from co_data_mingpan.negative_pool_core import source_enrichment as stage71


def test_source_row_uses_number_source_contract() -> None:
    history = [
        stage61.Draw(period=str(index), numbers=frozenset(range(1, 21)))
        for index in range(1, 8)
    ]
    row = _record("7")
    cache = stage71.stage69.OrganicCache(history, {row.period: 6})
    sources = stage71._source_row(row, cache)
    assert set(sources) == set(stage71.SOURCE_NAMES)
    assert all(len(source.ranked_numbers) == 80 for source in sources.values())


def test_insert_after_top10_preserves_prefix() -> None:
    row = _record("7")
    ranking = tuple(range(80, 0, -1))
    result = stage71._insert_after_top10(row, ranking)
    assert result[:10] == row.state.positive[:10]


def test_run_writes_stage71_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9500 + index), "numbers": list(range(1, 21))}
        for index in range(1, 34)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9500 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(10, 34)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9534",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage71.run(stage71.Stage71Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage71_architecture_source_enrichment"
    assert payload["llm_context"]["target_period"] == "9534"
    assert (tmp_path / "out" / "stage71_architecture_source_enrichment_report.json").exists()


def _record(period: str) -> stage61.Record:
    top_k = ({"score": 1.0, "ticket": [1, 2, 3, 4, 5]},)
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
