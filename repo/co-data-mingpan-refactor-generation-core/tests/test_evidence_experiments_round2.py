from __future__ import annotations

import json

from experiments.evidence_experiments.round2 import (
    normalized_component_attribution,
    null_sensitivity,
    selection_stability,
    temporal_input_audit,
)


def test_null_sensitivity_is_deterministic_and_reports_intervals() -> None:
    first = null_sensitivity(seed=7, simulations=4, periods=30, warmups=(10,), ticket_sizes=(2,))
    second = null_sensitivity(seed=7, simulations=4, periods=30, warmups=(10,), ticket_sizes=(2,))
    assert first == second
    cell = first["grid"][0]
    assert len(cell["absolute_rate_ci95"]) == 2
    assert 0.0 <= cell["absolute_rate"] <= 1.0


def test_selection_stability_exposes_selector_regression() -> None:
    rows = {
        "fixed": [{"period": str(index), "anchor_hits": 1, "band_hits": 1} for index in range(4)],
        "alternative": [{"period": str(index), "anchor_hits": 0, "band_hits": 0} for index in range(4)],
    }
    result = selection_stability(rows, fixed_champion="fixed", rolling_window=2)
    assert result["common_periods"] == ["0", "1", "2", "3"]
    assert result["policies"]["fixed"]["strategy_counts"] == {"fixed": 4}
    assert result["paired_vs_fixed"]["rolling"]["mean_delta"] == 0


def test_component_attribution_normalizes_ticket_sizes(tmp_path) -> None:
    report = {
        "rows": [{
            "period": "1",
            "actual": [1, 2, 3, 4, 5, 6],
            "anchors": [1, 3],
            "primary_ticket": [1, 3, 5, 7, 9],
            "user_flow": {
                "seed_ticket": [1, 3, 5, 7, 9, 11],
                "transformed_ticket": [2, 4, 5, 7, 6, 11],
                "shifts": [{"from": 1, "to": 2}, {"from": 3, "to": 4}],
                "kill_supplement": 6,
                "dropped_seed": 9,
            },
        }],
    }
    path = tmp_path / "stage193.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    result = normalized_component_attribution(path, bootstrap_samples=20)
    assert result["components"]["cold_supplement"]["selected_numbers"] == 1
    assert result["components"]["kill_supplement"]["mean_hit_rate"] == 1.0
    assert result["paired"]["kill_vs_dropped"]["mean_delta"] == 1


def test_temporal_audit_reports_same_day_and_leak_keys(tmp_path) -> None:
    archive = tmp_path / "2026001"
    archive.mkdir()
    (archive / "daily_prediction_report.json").write_text(json.dumps({
        "target": {"period": "2026001", "date": "2026-01-01"},
        "generated_at": "2026-01-01 10:00:00",
    }), encoding="utf-8")
    (archive / "stage52_decision.json").write_text(json.dumps({"generated_at": "01/01/2026 11:00:00"}), encoding="utf-8")
    (archive / "residual_attention_model.json").write_text(json.dumps({"generated_at": "2025-12-31 23:00:00"}), encoding="utf-8")
    result = temporal_input_audit(tmp_path, ["2026001"])
    assert result["state_counts"]["same_target_date"] == 2
    assert result["state_counts"]["before_target_date"] == 1
    assert result["leak_key_hits"] == []
