from __future__ import annotations

from webapp.services.multi_lottery_overview import _shape_frequency_lottery


def test_frequency_cost_shape_exposes_reference_and_high_frequency_views() -> None:
    row = {
        "lottery": "ssq",
        "lottery_name": "双色球",
        "frozen_plan": "单式 6+1",
        "frozen_plan_window": 300,
        "frozen_plan_metrics": {
            "100": {"cost_per_period": 2, "payout_rate": 0.06, "roi": -0.85},
            "300": {"cost_per_period": 2, "payout_rate": 0.067, "roi": -0.825},
            "500": {"cost_per_period": 2, "payout_rate": 0.064, "roi": -0.835},
        },
        "windows": {
            "300": {
                "highest_frequency": "超级复式 9+5",
                "pareto_frontier": ["单式 6+1", "超级复式 9+5"],
                "configs": [
                    {
                        "play": "超级复式 9+5",
                        "cost_per_period": 840,
                        "payout_rate": 0.38,
                    }
                ],
            }
        },
        "null_gate": {"null_p_value": 0.642, "familywise_pass": False},
    }
    shaped = _shape_frequency_lottery(row)
    assert shaped["reference_plan"] == "单式 6+1"
    assert shaped["reference_metrics"]["roi"] == -0.825
    assert shaped["high_frequency"]["play"] == "超级复式 9+5"
    assert shaped["high_frequency"]["cost_per_period"] == 840
    assert shaped["frontier"] == ["单式 6+1", "超级复式 9+5"]
