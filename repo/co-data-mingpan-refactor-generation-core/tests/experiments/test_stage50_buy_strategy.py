"""Tests for Stage50 buy strategy sweep."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "stage50_buy_strategy_run",
    ROOT / "experiments" / "stage50_buy_strategy_sweep" / "run.py",
)
_module = importlib.util.module_from_spec(_spec)
sys.modules["stage50_buy_strategy_run"] = _module
assert _spec.loader is not None
_spec.loader.exec_module(_module)

DEFAULT_MULTIPLIERS = _module.DEFAULT_MULTIPLIERS
FORWARD_PLAYS = _module.FORWARD_PLAYS
HISTORICAL_PLAYS = _module.HISTORICAL_PLAYS
Stage50Config = _module.Stage50Config
_bet_mode_builders = _module._bet_mode_builders
_cross_consensus = _module._cross_consensus
_deterministic_random_ranking = _module._deterministic_random_ranking
_make_dantuo_builder = _module._make_dantuo_builder
_make_fushi_builder = _module._make_fushi_builder
_make_single_builder = _module._make_single_builder
_stage40_union_ranked = _module._stage40_union_ranked
run = _module.run


def test_stage40_union_orders_by_weight() -> None:
    record = {
        "tickets": [
            {"ticket": [1, 2, 3, 4, 5], "verifier_score": 0.6},
            {"ticket": [1, 2, 6, 7, 8], "verifier_score": 0.5},
            {"ticket": [10, 11, 12, 13, 14], "verifier_score": 0.4},
        ],
    }
    ranking = _stage40_union_ranked(record)
    assert ranking[:2] == [1, 2]
    assert set(ranking) == {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14}


def test_single_builder_picks_top_n() -> None:
    build = _make_single_builder(5)
    tickets = build([10, 20, 30, 40, 50, 60], play="xuan5")
    assert tickets == ((10, 20, 30, 40, 50),)


def test_single_builder_returns_none_if_too_few() -> None:
    build = _make_single_builder(5)
    assert build([1, 2, 3], play="xuan5") is None


def test_fushi_builder_combinatorial_count() -> None:
    build = _make_fushi_builder(5, 7)
    tickets = build([1, 2, 3, 4, 5, 6, 7], play="xuan5")
    assert len(tickets) == 21
    assert all(len(t) == 5 for t in tickets)


def test_dantuo_builder_dan_appears_in_all_tickets() -> None:
    build = _make_dantuo_builder(5, dan_count=1, tuo_count=6)
    tickets = build([77, 1, 2, 3, 4, 5, 6, 7], play="xuan5")
    assert all(77 in t for t in tickets)
    assert len(tickets) == 15  # C(6, 4)


def test_deterministic_random_ranking_stable() -> None:
    r1 = _deterministic_random_ranking("2026100", 12)
    r2 = _deterministic_random_ranking("2026100", 12)
    assert r1 == r2
    assert len(set(r1)) == 12
    assert all(1 <= n <= 80 for n in r1)


def test_cross_consensus_picks_most_frequent() -> None:
    pools = {
        "a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        "b": [1, 2, 30, 40, 50, 60, 70, 80, 13, 14, 15, 16],
        "c": [1, 2, 30, 40, 17, 18, 19, 20, 21, 22, 23, 24],
    }
    consensus = _cross_consensus(pools)
    assert consensus[:2] == [1, 2]  # appear in all 3
    assert 30 in consensus[:5] and 40 in consensus[:5]  # appear in 2


def test_bet_mode_builders_yields_all_three() -> None:
    modes = [name for name, _ in _bet_mode_builders(5)]
    assert modes == ["single", "fushi", "dantuo"]


def test_run_end_to_end_writes_artifacts(tmp_path: Path) -> None:
    holdout = tmp_path / "holdout"
    for idx in range(1, 6):
        period = f"2099{idx:03d}"
        period_dir = holdout / period
        period_dir.mkdir(parents=True)
        (period_dir / "prediction.json").write_text(json.dumps({
            "period": period,
            "actual_numbers": list(range(1, 21)),
            "tickets": [
                {"ticket": [1, 2, 3, 4, 5], "verifier_score": 0.6, "source_layer": "baseline"},
                {"ticket": [1, 2, 6, 7, 8], "verifier_score": 0.5, "source_layer": "top_prob"},
                {"ticket": [3, 9, 10, 11, 12], "verifier_score": 0.4, "source_layer": "residual_aug"},
            ],
        }), encoding="utf-8")
    daily = tmp_path / "daily.json"
    daily.write_text(json.dumps({
        "target": {"period": "2099006"},
        "three_lines": [
            {"key": "mingpan", "pool12": list(range(1, 13))},
            {"key": "data", "pool12": list(range(5, 17))},
            {"key": "fusion", "pool12": list(range(3, 15))},
        ],
        "experiment_lines": [
            {"source": "residual_attention", "ticket": {"pool12": list(range(20, 32))}},
        ],
    }), encoding="utf-8")
    output_dir = tmp_path / "out"
    config = Stage50Config(
        holdout_dir=holdout, daily_report_path=daily, output_dir=output_dir,
        multipliers=(1, 5),
    )
    payload = run(config)
    assert payload["stage"] == "stage50_buy_strategy_sweep"
    assert (output_dir / "stage50_report.json").exists()
    assert (output_dir / "stage50_summary.md").exists()
    assert payload["historical_summary"]["configs_count"] >= 10
    assert payload["forward_summary"]["target_period"] == "2099006"
    assert payload["forward_summary"]["configs_count"] >= 20
    historical_plays = {c["play"] for c in payload["historical_configs"]}
    assert historical_plays.issubset(set(HISTORICAL_PLAYS))
    forward_plays = {c["play"] for c in payload["forward_configs"]}
    assert forward_plays.issubset(set(FORWARD_PLAYS))


def test_run_multiplier_neutral_on_roi(tmp_path: Path) -> None:
    """Multiplier should multiply stake & payout equally → ROI unchanged."""
    holdout = tmp_path / "holdout"
    for idx in range(1, 4):
        period = f"2099{idx:03d}"
        period_dir = holdout / period
        period_dir.mkdir(parents=True)
        (period_dir / "prediction.json").write_text(json.dumps({
            "period": period,
            "actual_numbers": list(range(1, 21)),
            "tickets": [{"ticket": [1, 2, 3, 4, 5], "verifier_score": 0.7, "source_layer": "baseline"}],
        }), encoding="utf-8")
    daily = tmp_path / "daily.json"
    daily.write_text(json.dumps({
        "target": {"period": "X"},
        "three_lines": [{"key": "mingpan", "pool12": list(range(1, 13))}],
    }), encoding="utf-8")
    config = Stage50Config(holdout_dir=holdout, daily_report_path=daily,
                          output_dir=tmp_path / "out", multipliers=(1, 5, 10))
    payload = run(config)
    grouped: dict[tuple[str, str, str], list[float]] = {}
    for c in payload["historical_configs"]:
        if c["source"] != "stage40_union":
            continue
        grouped.setdefault((c["source"], c["play"], c["mode"]), []).append(c["roi"])
    for key, rois in grouped.items():
        if len(rois) >= 2 and rois[0] != 0:
            assert all(abs(r - rois[0]) < 1e-4 for r in rois), f"ROI not multiplier-neutral for {key}: {rois}"
