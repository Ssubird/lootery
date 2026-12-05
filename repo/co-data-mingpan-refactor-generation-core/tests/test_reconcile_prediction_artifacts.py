from __future__ import annotations

import json
from pathlib import Path

import pytest

from co_data_mingpan.artifact_generation import publish_generation
from co_data_mingpan.reconciliation.artifact_hits import (
    PredictionArtifactConfig,
    build_prediction_artifacts,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_collects_all_forward_prediction_tickets(tmp_path: Path) -> None:
    period = "2026200"
    archive = tmp_path / "reports" / "archive" / period
    actual = frozenset({1, 2, 3, 4, 9, 10})
    _write_json(
        archive / "stage40_daily_decision.json",
        {
            "period": period,
            "main": {"ticket": [1, 2, 70, 71, 72], "source_layer": "hero"},
            "exploration": [{"ticket": [3, 4, 5, 6, 7], "source_layer": "probe"}],
        },
    )
    _write_json(
        archive / "live_forecast.json",
        {
            "period": period,
            "top_k": [
                {"ticket": [1, 2, 3, 4, 80], "source_layer": "residual_raw_top5"},
                {"ticket": [70, 71, 72, 73, 74], "source_layer": "cold"},
            ],
        },
    )
    _write_json(
        archive / "stage140_forward_rule_pipeline.json",
        {"target": {"period": period}, "outputs": [{"name": "balanced6", "numbers": ["1", "9", "10", "30", "31"]}]},
    )
    _write_json(
        archive / "stage166_neighbor_offset_sixcode_sweep.json",
        {"future_period": period, "next_predictions": [{"name": "top", "ticket": [1, 2, 3, 70, 71, 72]}]},
    )
    _write_json(
        archive / "stage193_anchor_deep_compressor.json",
        {
            "architecture": {"strategy": "anchor_user_neighbor_kill_edge_flow"},
            "current": {
                "period": period,
                "primary_ticket": [1, 2, 3, 9, 71],
                "hedge_ticket": [3, 4, 10, 72, 73],
                "user_flow": {
                    "seed_ticket": [1, 2, 3, 9, 71, 72],
                    "transformed_ticket": [3, 4, 9, 10, 72, 73],
                },
            },
        },
    )

    result = build_prediction_artifacts(
        PredictionArtifactConfig(period=period, archive_period=archive, actual_numbers=actual, root=tmp_path)
    )

    assert result["available"] is True
    assert result["best"]["source"] == "heuristic_live_forecast"
    assert result["best"]["label"] == "top_k#1 residual_raw_top5"
    assert result["best"]["hits"] == 4
    sources = {row["source"] for row in result["rows"]}
    assert {
        "legacy_stage40",
        "heuristic_live_forecast",
        "stage140",
        "stage166",
        "legacy_stage193",
    } <= sources
    shadow = [row for row in result["rows"] if row["source"] == "legacy_stage193"]
    assert {row["label"] for row in shadow} == {
        "user_flow_seed6",
        "user_flow_retain_anchor_shift4_kill_ring6",
    }
    assert result["ge4_count"] == 3


def test_records_target_mismatches_as_skipped(tmp_path: Path) -> None:
    period = "2026200"
    archive = tmp_path / "reports" / "archive" / period
    _write_json(
        archive / "stage40_daily_decision.json",
        {"period": "2026201", "main": {"ticket": [1, 2, 3, 4, 5]}},
    )

    result = build_prediction_artifacts(
        PredictionArtifactConfig(
            period=period,
            archive_period=archive,
            actual_numbers=frozenset({1, 2, 3}),
            root=tmp_path,
        )
    )

    assert result["available"] is False
    assert len(result["skipped"]) == 1
    skipped = result["skipped"][0]
    assert skipped["source"] == "legacy_stage40"
    assert skipped["artifact"] == str(Path("reports") / "archive" / period / "stage40_daily_decision.json")
    assert skipped["reason"] == "target_period_mismatch"
    assert skipped["target_period"] == "2026201"
    assert skipped["period"] == period


def test_collects_current_live_gbm_generation_and_renamed_heuristic(tmp_path: Path) -> None:
    period = "2026200"
    archive = tmp_path / "reports" / "archive" / period
    source = tmp_path / "forecast-source"
    source.mkdir()
    generation_id = "live-gbm-generation"
    daily = source / "daily_forecast.json"
    live = source / "live_forecast.json"
    _write_json(
        daily,
        {
            "generation_id": generation_id,
            "period": period,
            "main": {"ticket": [1, 2, 3, 4, 70], "source_layer": "daily_main"},
            "exploration": [],
        },
    )
    _write_json(
        live,
        {
            "generation_id": generation_id,
            "target_period": period,
            "portfolio": {
                "main": [{"ticket": [1, 2, 3, 4, 70], "source_layer": "daily_main"}],
                "exploration": [],
            },
            "top_k": [{"ticket": [1, 2, 3, 4, 5], "source_layer": "verifier_top"}],
        },
    )
    publish_generation(
        {"daily_forecast.json": daily, "live_forecast.json": live},
        archive,
        generation_id=generation_id,
    )
    _write_json(
        archive / "heuristic_live_forecast.json",
        {
            "period": period,
            "top_k": [{"ticket": [1, 2, 3, 60, 61], "source_layer": "heuristic"}],
        },
    )
    _write_json(
        archive / "stage52_decision.json",
        {
            "target_period": period,
            "portfolio": {"main": [{"ticket": [70, 71, 72, 73, 74]}]},
        },
    )

    result = build_prediction_artifacts(
        PredictionArtifactConfig(
            period=period,
            archive_period=archive,
            actual_numbers=frozenset({1, 2, 3, 4, 5}),
            root=tmp_path,
        )
    )

    sources = {row["source"] for row in result["rows"]}
    assert "live_gbm_forecast" in sources
    assert "heuristic_live_forecast" in sources
    assert "legacy_stage52" not in sources
    assert result["best"]["source"] == "live_gbm_forecast"
    assert result["best"]["hits"] == 5


def test_rejects_partial_current_live_gbm_generation(tmp_path: Path) -> None:
    period = "2026200"
    archive = tmp_path / "reports" / "archive" / period
    _write_json(
        archive / "live_forecast.json",
        {"target_period": period, "portfolio": {"main": []}},
    )

    with pytest.raises(FileNotFoundError, match="generation marker missing"):
        build_prediction_artifacts(
            PredictionArtifactConfig(
                period=period,
                archive_period=archive,
                actual_numbers=frozenset(),
                root=tmp_path,
            )
        )
