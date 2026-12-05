"""Tests for live_forecast module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from co_data_mingpan.domain.selection import DISJOINT
from co_data_mingpan.predict.live_forecast import (
    LiveForecastConfig,
    build_live_forecast,
    collect_lines,
    generate_candidates,
    score_ticket,
    select_diverse_subset,
)


def _sample_daily(tmp_path: Path) -> Path:
    payload = {
        "target": {"period": "2099001", "date": "2099-01-01"},
        "three_lines": [
            {
                "key": "mingpan", "label": "命盘线",
                "pool12": [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 1],
                "pick5": [40, 41, 42, 43, 44],
                "method": "legacy", "source": "archive",
            },
            {
                "key": "data", "label": "数据线",
                "pool12": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 40, 50],
                "pick5": [1, 2, 3, 4, 5],
                "method": "kernel", "source": "kernel",
            },
            {
                "key": "fusion", "label": "融合线",
                "pool12": [1, 2, 3, 40, 50, 60, 61, 62, 63, 64, 65, 66],
                "pick5": [1, 2, 3, 40, 50],
                "method": "fusion", "source": "fusion",
            },
        ],
        "experiment_lines": [
            {
                "source": "residual_attention",
                "ticket": {
                    "pool12": [70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 1],
                    "pick5": [70, 71, 72, 73, 74],
                },
                "source_note": "residual_attention_ml",
            },
        ],
    }
    path = tmp_path / "daily.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_collect_lines_includes_residual(tmp_path: Path) -> None:
    daily = json.loads(_sample_daily(tmp_path).read_text(encoding="utf-8"))
    lines = collect_lines(daily)
    assert [line.key for line in lines] == ["mingpan", "data", "fusion", "residual"]
    assert lines[-1].label == "残差线"
    assert lines[-1].pick5 == (70, 71, 72, 73, 74)


def test_score_ticket_consensus_bonus_applied() -> None:
    daily = json.loads(_sample_daily(Path("/tmp")).read_text(encoding="utf-8")) if False else None
    from co_data_mingpan.predict.live_forecast import Line
    lines = [
        Line("a", "a", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), (1, 2, 3, 4, 5), "x"),
        Line("b", "b", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), (1, 2, 3, 4, 5), "x"),
        Line("c", "c", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), (1, 2, 3, 4, 5), "x"),
    ]
    res = score_ticket([1, 2, 3, 4, 5], lines, cross_bonus=0.5)
    assert res["consensus_3plus_count"] == 5
    assert res["cross_line_avg"] == 3.0
    assert 0.80 <= res["score"] <= 1.0


def test_score_ticket_disjoint_ticket_low_score() -> None:
    from co_data_mingpan.predict.live_forecast import Line
    lines = [Line("a", "a", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), (1, 2, 3, 4, 5), "x")]
    res = score_ticket([60, 61, 62, 63, 64], lines, cross_bonus=0.5)
    assert res["score"] == 0.0
    assert res["consensus_3plus_count"] == 0


def test_generate_candidates_dedup_and_cover_each_line(tmp_path: Path) -> None:
    daily = json.loads(_sample_daily(tmp_path).read_text(encoding="utf-8"))
    lines = collect_lines(daily)
    candidates = generate_candidates(lines)
    sources = {row["source_layer"] for row in candidates}
    assert "data_raw_top5" in sources
    assert "mingpan_raw_top5" in sources
    assert "fusion_raw_top5" in sources
    assert "residual_raw_top5" in sources
    sigs = {tuple(sorted(row["ticket"])) for row in candidates}
    assert len(sigs) == len(candidates), "candidates not deduped"


def test_cross_consensus_top5_produced_when_unique() -> None:
    from co_data_mingpan.predict.live_forecast import Line
    lines = [
        Line("a", "a", (10, 11, 12, 13, 14, 20, 30, 40, 50, 60, 70, 80), (10, 11, 12, 13, 14), "x"),
        Line("b", "b", (10, 11, 20, 21, 22, 30, 40, 50, 60, 70, 80, 1), (10, 11, 20, 21, 22), "x"),
        Line("c", "c", (10, 20, 30, 31, 32, 40, 50, 60, 70, 80, 1, 2), (10, 20, 30, 31, 32), "x"),
    ]
    candidates = generate_candidates(lines)
    sources = {row["source_layer"] for row in candidates}
    assert "cross_consensus_top5" in sources, f"cross_consensus_top5 missing in {sources}"


def test_select_diverse_subset_caps_shared_numbers() -> None:
    rows = [
        {"ticket": [1, 2, 3, 4, 5], "score": 1.0},
        {"ticket": [1, 2, 3, 4, 6], "score": 0.9},   # 与 #1 共 4 个号 > 1 → skip
        {"ticket": [5, 10, 11, 12, 13], "score": 0.8},  # 与 #1 共 1 个号 → keep
        {"ticket": [10, 11, 12, 13, 15], "score": 0.7},  # 与 #3 共 4 个号 → skip
        {"ticket": [20, 21, 22, 23, 24], "score": 0.6},  # 互不共号 → keep
    ]
    selected = select_diverse_subset(rows, max_size=5, max_shared=1)
    assert [row["score"] for row in selected] == [1.0, 0.8, 0.6]


def test_select_diverse_subset_disjoint_rejects_any_shared_number() -> None:
    rows = [
        {"ticket": [1, 2, 3, 4, 5], "score": 1.0},
        {"ticket": [5, 10, 11, 12, 13], "score": 0.9},  # 共 1 个号，DISJOINT 下也要剔除
        {"ticket": [20, 21, 22, 23, 24], "score": 0.8},
    ]
    selected = select_diverse_subset(rows, max_size=5, max_shared=DISJOINT)
    assert [row["score"] for row in selected] == [1.0, 0.8]


def test_build_live_forecast_end_to_end(tmp_path: Path) -> None:
    daily_path = _sample_daily(tmp_path)
    output_path = tmp_path / "live.json"
    config = LiveForecastConfig(daily_report_path=daily_path, output_path=output_path)
    payload = build_live_forecast(config)
    assert payload["period"] == "2099001"
    assert payload["kind"] == "live_forecast"
    assert payload["candidate_pool_size"] >= 8
    assert 1 <= len(payload["main"]) <= 5
    assert all(len(row["ticket"]) == 5 for row in payload["top_k"])
    assert payload["top_k"][0]["score"] >= payload["top_k"][-1]["score"]


def test_build_live_forecast_raises_without_target_period(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"three_lines": []}), encoding="utf-8")
    config = LiveForecastConfig(daily_report_path=bad, output_path=tmp_path / "out.json")
    with pytest.raises(ValueError, match="target.period"):
        build_live_forecast(config)


def test_build_live_forecast_raises_with_too_few_lines(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "target": {"period": "2099002"},
        "three_lines": [
            {"key": "a", "label": "A", "pool12": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "pick5": [1, 2, 3, 4, 5]},
        ],
    }), encoding="utf-8")
    config = LiveForecastConfig(daily_report_path=bad, output_path=tmp_path / "out.json")
    with pytest.raises(ValueError, match="need >=3 lines"):
        build_live_forecast(config)
