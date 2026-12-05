"""reconcile_fusion_lines — 四线 pick5/pool12 命中留痕 (改造计划 ③).

Hit-count only: records pick5/pool12 hits per line, never ROI/ranking/"more
accurate" — 快乐8 iid 不可预测,命中数不得当挑线卖点 (G1/G5). These tests pin the
hit math, the per-line target_period tag, and that both daily(三线) and residual
snapshots are picked up.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from co_data_mingpan.artifact_generation import publish_generation

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "run_reconciliation", ROOT / "scripts" / "run_reconciliation.py"
)
recon = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(recon)


def _write_daily(archive: Path, target: str, three_lines: list[dict]) -> None:
    (archive / "daily_prediction_report.json").write_text(
        json.dumps({"target": {"period": target}, "three_lines": three_lines}),
        encoding="utf-8",
    )


def _write_residual(archive: Path, target: str, pool12: list[int]) -> None:
    (archive / "residual_attention_model.json").write_text(
        json.dumps({"current": {"target_period": target, "pool12": pool12,
                                 "pool10": pool12[:10], "pick5": pool12[:5]}}),
        encoding="utf-8",
    )


def test_counts_pick5_and_pool12_hits(tmp_path: Path) -> None:
    actual = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
    _write_daily(tmp_path, "2026200", [
        {"key": "data", "pick5": [1, 2, 3, 50, 51], "pool12": [1, 2, 3, 4, 5, 60, 61, 62, 63, 64, 65, 66]},
    ])
    out = recon.reconcile_fusion_lines(tmp_path, actual)
    assert out["available"] is True
    row = out["lines"][0]
    assert row["line"] == "data"
    assert row["pick5_hits"] == 3       # 1,2,3 ∈ actual; 50,51 ∉
    assert row["pool12_hits"] == 5      # 1..5 ∈ actual
    assert row["target_period"] == "2026200"


def test_picks_up_residual_snapshot_with_its_own_target(tmp_path: Path) -> None:
    actual = {47, 41, 19, 9, 10}
    _write_residual(tmp_path, "2026201", [47, 41, 19, 9, 10, 13, 1, 78, 28, 42, 11, 18])
    out = recon.reconcile_fusion_lines(tmp_path, actual)
    residual = [ln for ln in out["lines"] if ln["line"] == "residual"]
    assert len(residual) == 1
    assert residual[0]["pick5_hits"] == 5
    assert residual[0]["target_period"] == "2026201"


def test_both_daily_and_residual_present(tmp_path: Path) -> None:
    _write_daily(tmp_path, "2026200", [{"key": "fusion", "pick5": [1], "pool12": [1]}])
    _write_residual(tmp_path, "2026200", [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
    out = recon.reconcile_fusion_lines(tmp_path, {1, 2})
    keys = {ln["line"] for ln in out["lines"]}
    assert keys == {"fusion", "residual"}


def test_unavailable_when_no_snapshots(tmp_path: Path) -> None:
    assert recon.reconcile_fusion_lines(tmp_path, {1, 2, 3}) == {"available": False}


def test_reconcile_live_gbm_uses_validated_daily_generation(tmp_path: Path) -> None:
    period = "2026200"
    source = tmp_path / "source"
    archive = tmp_path / period
    source.mkdir()
    generation_id = "g-live"
    daily = source / "daily_forecast.json"
    live = source / "live_forecast.json"
    daily.write_text(
        json.dumps(
            {
                "generation_id": generation_id,
                "period": period,
                "main": {"ticket": [1, 2, 3, 60, 61], "source_layer": "main"},
                "exploration": [{"ticket": [4, 5, 6, 62, 63], "source_layer": "probe"}],
                "abstain": False,
            }
        ),
        encoding="utf-8",
    )
    live.write_text(
        json.dumps(
            {
                "generation_id": generation_id,
                "target_period": period,
                "portfolio": {"main": [], "exploration": []},
            }
        ),
        encoding="utf-8",
    )
    publish_generation(
        {"daily_forecast.json": daily, "live_forecast.json": live},
        archive,
        generation_id=generation_id,
    )

    result = recon.reconcile_live_gbm_forecast(
        archive,
        {1, 2, 3, 4, 5},
        expected_period=period,
    )

    assert result["artifact_schema"] == "live_gbm_forecast_v1"
    assert result["generation_id"] == generation_id
    assert result["main"][0]["hits"] == 3
    assert result["exploration"][0]["hits"] == 2


def test_reconcile_live_gbm_marks_legacy_stage52_schema(tmp_path: Path) -> None:
    period = "2026200"
    archive = tmp_path / period
    archive.mkdir()
    (archive / "stage52_decision.json").write_text(
        json.dumps(
            {
                "target_period": period,
                "portfolio": {
                    "main": [{"ticket": [1, 2, 3, 60, 61], "source_layer": "legacy"}],
                    "exploration": [],
                },
            }
        ),
        encoding="utf-8",
    )

    result = recon.reconcile_live_gbm_forecast(
        archive,
        {1, 2, 3},
        expected_period=period,
    )

    assert result["artifact_schema"] == "legacy_stage52_v0"
    assert result["source_artifact"] == "stage52_decision.json"
    assert result["main"][0]["hits"] == 3


def test_reconcile_live_gbm_rejects_partial_generation(tmp_path: Path) -> None:
    period = "2026200"
    archive = tmp_path / period
    archive.mkdir()
    (archive / "live_forecast.json").write_text(
        json.dumps({"target_period": period, "portfolio": {"main": []}}),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="generation marker missing"):
        recon.reconcile_live_gbm_forecast(archive, set(), expected_period=period)
