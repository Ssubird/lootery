"""Tests for Stage77 organic multi-decision fusion."""

from __future__ import annotations

import json
from pathlib import Path

from co_data_mingpan.negative_pool_core.common import Plan
from experiments.stage77_organic_multi_decision_fusion import run as stage77


def test_weights_are_normalized() -> None:
    metrics = {
        "pair_insert4": _metrics(0.4),
        "pairwise_insert4": _metrics(0.2),
    }
    weights = stage77._weights(("pair_insert4", "pairwise_insert4"), metrics)
    assert round(sum(weights.values()), 6) == 1.0
    assert weights["pair_insert4"] > weights["pairwise_insert4"]


def test_rrf_keeps_blocked_numbers_out_of_scores() -> None:
    rows = (
        Plan("a", "x", tuple(range(1, 81)), tuple(range(1, 41)), (79, 80)),
        Plan("b", "x", tuple(range(80, 0, -1)), tuple(range(40, 0, -1)), (79, 80)),
    )
    scores = stage77._rrf_scores(rows, {"a": 0.5, "b": 0.5}, prefix=(1, 2), blocked=(79, 80))
    assert 1 not in scores
    assert 80 not in scores
    assert scores[3] > 0


def test_run_writes_stage77_report(tmp_path: Path) -> None:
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
    payload = stage77.run(stage77.Stage77Config(history, stage39, live, tmp_path / "out"))
    assert payload["stage"] == "stage77_organic_multi_decision_fusion"
    assert payload["forward"]["source_plans"]
    assert (tmp_path / "out" / "stage77_organic_multi_decision_report.json").exists()


def _metrics(score: float) -> dict[str, object]:
    return {
        "pool": {
            str(size): {"delta": {"mean_diff": score}}
            for size in (12, 20, 30, 40)
        },
        "diff": {
            str(size): {"avg_net_hits": score}
            for size in (20, 30, 40)
        },
    }
