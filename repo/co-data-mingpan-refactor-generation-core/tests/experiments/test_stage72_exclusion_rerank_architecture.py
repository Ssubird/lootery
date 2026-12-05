"""Tests for Stage72 exclusion-first architecture rerank."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core import exclusion as stage72
from co_data_mingpan.negative_pool_core import records as stage61


def test_remove_then_append_pushes_blocked_to_tail() -> None:
    ranking = tuple(range(1, 81))
    blocked = (2, 4, 6)
    result = stage72._remove_then_append(ranking, blocked)
    assert result[:3] == (1, 3, 5)
    assert all(number in result[-3:] for number in blocked)


def test_negative_pool_respects_protected_prefix() -> None:
    row = _record("7")
    ranked = stage72.RankedPeriod(
        period="7",
        positive_rank=tuple(range(1, 81)),
        negative_rank=tuple(range(1, 81)),
        probabilities={number: float(number) for number in range(1, 81)},
    )
    pool = stage72._negative_pool(row, ranked, size=5, protected_prefix=5)
    assert pool == (6, 7, 8, 9, 10)


def test_run_writes_stage72_report(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps([
        {"period": str(9600 + index), "numbers": list(range(1, 21))}
        for index in range(1, 36)
    ]), encoding="utf-8")
    stage39 = tmp_path / "stage39.json"
    stage39.write_text(json.dumps({
        "decisions": [
            {
                "period": str(9600 + index),
                "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
            }
            for index in range(10, 36)
        ],
    }), encoding="utf-8")
    live = tmp_path / "live.json"
    live.write_text(json.dumps({
        "period": "9636",
        "top_k": [{"score": 1.0, "ticket": [1, 2, 3, 4, 5]}],
    }), encoding="utf-8")
    payload = stage72.run(stage72.Stage72Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage72_exclusion_rerank_architecture"
    assert payload["forward"]["target_period"] == "9636"
    assert (tmp_path / "out" / "stage72_exclusion_rerank_report.json").exists()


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
