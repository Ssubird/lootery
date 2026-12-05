"""Tests for 30-period holdout replay."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from co_data_mingpan.holdout.replay import (
    PAYOUT_HIT3,
    PAYOUT_HIT4,
    PAYOUT_HIT5,
    TICKET_STAKE,
    HoldoutConfig,
    _portfolio_payout,
    _portfolio_roi,
    _score_period,
    build_holdout,
)
from co_data_mingpan.evaluation.keno8_math import prize_for_hits, validate_prize_table


def _make_history_and_stage40(tmp_path: Path) -> tuple[Path, Path]:
    history = [
        {"period": f"20{1000+idx:05d}", "numbers": list(range(idx % 5 + 1, idx % 5 + 21))}
        for idx in range(1, 36)
    ]
    history_path = tmp_path / "hist.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")
    portfolios = []
    for idx in range(1, 36):
        period = f"20{1000+idx:05d}"
        portfolios.append({
            "period": period,
            "abstain": False,
            "candidate_pool_size": 10,
            "verifier_top1_score": 0.7,
            "portfolio_avg_shared_numbers": 0.3,
            "tickets": [
                {"ticket": [1, 2, 3, 4, 5], "source_layer": "baseline", "verifier_score": 0.7},
                {"ticket": [6, 7, 8, 9, 10], "source_layer": "top_prob", "verifier_score": 0.6},
                {"ticket": [50, 60, 70, 75, 80], "source_layer": "residual_aug", "verifier_score": 0.55},
            ],
        })
    stage40 = {"portfolios": portfolios}
    stage40_path = tmp_path / "stage40.json"
    stage40_path.write_text(json.dumps(stage40), encoding="utf-8")
    return stage40_path, history_path


def test_prize_table_is_validated_against_published_payout_ratio() -> None:
    """The replay payouts must come from the self-validating official table."""
    validate_prize_table()
    assert (PAYOUT_HIT3, PAYOUT_HIT4, PAYOUT_HIT5) == (3, 21, 1000)


def test_portfolio_payout_hit3_and_hit4() -> None:
    tickets = [
        {"hits": 3}, {"hits": 4}, {"hits": 1}, {"hits": 5},
    ]
    payout = _portfolio_payout(tickets)
    assert payout == 3 + 21 + 0 + 1000


def test_portfolio_roi_zero_stake() -> None:
    assert _portfolio_roi([]) == 0.0


def test_portfolio_roi_break_even() -> None:
    tickets = [{"hits": 3}]
    roi = _portfolio_roi(tickets)
    assert roi == (PAYOUT_HIT3 - TICKET_STAKE) / TICKET_STAKE


def test_score_period_computes_hits_and_payout() -> None:
    entry = {
        "period": "P001", "abstain": False, "candidate_pool_size": 10,
        "verifier_top1_score": 0.7, "portfolio_avg_shared_numbers": 0.3,
        "tickets": [
            {"ticket": [1, 2, 3, 4, 5], "source_layer": "baseline", "verifier_score": 0.7},
            {"ticket": [10, 11, 12, 13, 14], "source_layer": "top_prob", "verifier_score": 0.6},
        ],
    }
    actual = {1, 2, 3, 4, 6, 7, 8, 9, 10}
    record = _score_period(entry, actual, commit_sha="abc1234")
    assert record["period"] == "P001"
    assert record["max_hits"] == 4
    assert record["hit3_count"] == 1
    assert record["hit4_count"] == 1
    assert record["hit5_count"] == 0
    assert record["ticket_count"] == 2
    assert record["stake"] == 4
    assert record["payout"] == 21
    assert record["roi"] == (21 - 4) / 4
    assert record["commit_sha"] == "abc1234"
    assert record["actual_numbers"] == sorted(actual)


def test_build_holdout_writes_per_period_and_summary(tmp_path: Path) -> None:
    stage40_path, history_path = _make_history_and_stage40(tmp_path)
    output_dir = tmp_path / "holdout"
    config = HoldoutConfig(
        stage40_report_path=stage40_path,
        history_path=history_path,
        output_dir=output_dir,
        holdout_size=10,
    )
    payload = build_holdout(config)
    assert payload["holdout_size"] == 10
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "summary.md").exists()
    period_dirs = [d for d in output_dir.iterdir() if d.is_dir()]
    assert len(period_dirs) == 10
    sample = json.loads((period_dirs[0] / "prediction.json").read_text(encoding="utf-8"))
    assert "period" in sample
    assert "commit_sha" in sample
    assert "actual_numbers" in sample
    assert sample["ticket_count"] == 3


def test_build_holdout_summary_aggregates_correctly(tmp_path: Path) -> None:
    stage40_path, history_path = _make_history_and_stage40(tmp_path)
    config = HoldoutConfig(
        stage40_report_path=stage40_path, history_path=history_path,
        output_dir=tmp_path / "out", holdout_size=10,
    )
    payload = build_holdout(config)
    s = payload["summary"]
    assert s["period_count"] == 10
    assert s["total_stake"] == 10 * 3 * 2
    assert 0.0 <= s["hit3_rate"] <= 1.0
    assert s["hit3_periods"] >= s["hit4_periods"] >= s["hit5_periods"]
