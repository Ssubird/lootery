from __future__ import annotations

from experiments.multi_lottery_evidence.run import (
    _apply_familywise_null,
    _metric,
    _stability,
    pareto_frontier,
    select_balanced,
)


def _config(play: str, cost: float, payout: float, roi: float = -0.5) -> dict:
    return {
        "play": play,
        "mode": "test",
        "ticket_count_per_period": int(cost / 2),
        "period_count": 100,
        "total_stake": cost * 100,
        "payout_periods": int(payout * 100),
        "payout_rate": payout,
        "roi": roi,
        "total_gross": cost * 100 * (1 + roi),
        "best_period_net": 0.0,
        "tier_distribution": {},
    }


def test_metric_exposes_unit_cost_efficiency() -> None:
    row = _metric(_config("single", 2, 0.06))
    assert row["cost_per_period"] == 2.0
    assert row["payout_rate_per_yuan"] == 0.03


def test_pareto_frontier_removes_cost_frequency_dominated_play() -> None:
    configs = [
        _metric(_config("cheap", 2, 0.05)),
        _metric(_config("dominated", 4, 0.05)),
        _metric(_config("frequency", 8, 0.25)),
    ]
    assert [row["play"] for row in pareto_frontier(configs)] == ["cheap", "frequency"]


def test_select_balanced_is_explicitly_one_candidate() -> None:
    frontier = pareto_frontier(
        [_metric(_config("a", 2, 0.06)), _metric(_config("b", 4, 0.10))]
    )
    assert select_balanced(frontier)["play"] == "a"


def test_stability_marks_positive_short_window_flip_and_single_hit() -> None:
    windows = {
        "100": {"configs": [_metric(_config("rare", 2, 0.01, 0.20))]},
        "300": {"configs": [_metric(_config("rare", 2, 0.02, -0.10))]},
        "500": {"configs": [_metric(_config("rare", 2, 0.02, -0.20))]},
    }
    result = _stability(windows)
    assert result["positive_roi_flips"][0]["play"] == "rare"
    assert result["single_hit_positive"][0]["play"] == "rare"


def test_familywise_null_does_not_mutate_raw_gate() -> None:
    reports = [
        {"lottery": "a", "null_gate": {"null_p_value": 0.02, "null_pass": True}},
        {"lottery": "b", "null_gate": {"null_p_value": 0.04, "null_pass": True}},
    ]
    corrected = _apply_familywise_null(reports)
    assert corrected[0]["null_gate"]["familywise_alpha"] == 0.025
    assert corrected[0]["null_gate"]["familywise_pass"] is True
    assert corrected[1]["null_gate"]["familywise_pass"] is False
    assert "familywise_pass" not in reports[0]["null_gate"]
