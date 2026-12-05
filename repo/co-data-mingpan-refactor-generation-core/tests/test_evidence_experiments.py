from __future__ import annotations

import json

from experiments.evidence_experiments.run import (
    component_attribution,
    random_falsification,
    selection_policy_forward,
)


def test_random_falsification_is_deterministic() -> None:
    first = random_falsification(seed=7, simulations=3)
    second = random_falsification(seed=7, simulations=3)
    assert first == second
    assert first["decision"] == "falsification_only"


def test_selection_policy_uses_only_common_rows(tmp_path) -> None:
    report = {
        "recommendation": {"best_top2_strategy": "stage188_mainline_static_spread"},
        "strategies": {
            name: {"top2": {"recent_rows": [
                {"period": str(period), "anchor_hits": period % 3, "band_hits": period % 4}
                for period in (1, 2, 3)
            ]}}
            for name in ("stage188_mainline_static_spread", "focused_static_spread", "stage187_static_spread")
        },
    }
    path = tmp_path / "stage192.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    result = selection_policy_forward(path)
    assert result["common_periods"] == ["1", "2", "3"]
    assert all(row["selection_history_periods"] == index for index, row in enumerate(result["rows"]["fixed_champion"]))


def test_component_attribution_reports_paired_rows(tmp_path) -> None:
    report = {
        "rows": [
            {"period": "1", "actual": [1, 2], "anchors": [1, 3], "primary_hits": 1,
             "user_flow": {"seed_hits": 2, "transformed_hits": 2, "transformed_ticket": [1, 2], "kill_supplement": 2}},
        ]
    }
    path = tmp_path / "stage193.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    result = component_attribution(path)
    assert result["summary"]["deep_fusion"]["paired_delta_vs_anchors"] == 0
    assert result["summary"]["kill_ring"]["wins_ties_losses"]["wins"] == 1
