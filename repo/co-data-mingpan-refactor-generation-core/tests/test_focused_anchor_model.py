import json

import pytest

from co_data_mingpan.anchor_pipeline.anchor_features import AnchorRow, FEATURE_KEYS, number_range
from co_data_mingpan.anchor_pipeline.focused_anchor_null import (
    random_band_expected,
    unconstrained_band_expected,
)
from co_data_mingpan.anchor_pipeline.focused_anchor_model import (
    FROZEN_CHAMPIONS,
    SOURCE_ANCHOR_VARIANTS,
    add_source_anchor_features,
    load_source_anchor_signals,
    validate_development_actuals,
)
from co_data_mingpan.anchor_pipeline.focused_anchor_report import recommendation
from co_data_mingpan.anchor_pipeline.anchor_objective_mainline import read_upstream_decision


def test_load_source_anchor_signals_reads_historical_and_current(tmp_path) -> None:
    report = tmp_path / "source_anchor.json"
    rows = [
        {"target": "2026001", "variant": variant, "main1_ticket": [1, 2, 3, 4, 5]}
        for variant in SOURCE_ANCHOR_VARIANTS
    ]
    current = {"target": "2026002"}
    current.update({variant: {"main1": [6, 7, 8, 9, 10]} for variant in SOURCE_ANCHOR_VARIANTS})
    report.write_text(json.dumps({"rows": rows, "current": current}), encoding="utf-8")

    signals = load_source_anchor_signals(report)

    assert signals.current_period == "2026002"
    assert signals.historical["2026001"]["upstream_anchor_rows"] == (1, 2, 3, 4, 5)
    assert signals.current["root_anchor_cold50"] == (6, 7, 8, 9, 10)


def test_add_source_anchor_features_marks_center_and_neighbors() -> None:
    base = AnchorRow(
        period="2026001",
        date="",
        source="unit",
        features={number: {key: 0.0 for key in FEATURE_KEYS} for number in number_range()},
        labels={number: () for number in number_range()},
        line_order={},
        actual=None,
    )
    tickets = {
        "upstream_anchor_rows": (10, 20, 30, 40, 50),
        "root_anchor_cold50": (10, 21, 31, 41, 51),
        "root_anchor_neighbor": (12, 22, 32, 42, 52),
    }

    row = add_source_anchor_features(base, tickets)

    assert row.features[10]["source_anchor_upstream_exact"] == 1.0
    assert row.features[9]["source_anchor_upstream_nei"] == 1.0
    assert row.features[11]["source_anchor_upstream_nei"] == 1.0
    assert row.features[10]["source_anchor_cold_exact"] == 1.0
    assert row.features[10]["source_anchor_consensus_exact"] == 2.0
    assert "upstream_anchor_rows:exact" in row.labels[10]


def test_recommendation_uses_frozen_champion_not_report_winner() -> None:
    strategies = {
        name: {
            "top2": {"summary": {"periods": 1, "avg_anchor_lift": score, "avg_band_lift": score, "recent_avg_anchor_hits": score}},
            "top3": {"summary": {"periods": 1, "avg_anchor_lift": score, "avg_band_lift": score, "recent_avg_anchor_hits": score}},
            "top5": {"summary": {"periods": 1, "avg_anchor_lift": score, "avg_band_lift": score, "recent_avg_anchor_hits": score}},
        }
        for name, score in {
            "anchor_mainline_static_spread": 0.1,
            "focused_static_spread": 0.2,
            "anchor_first_static_spread": 0.3,
            "challenger": 99.0,
        }.items()
    }
    current = {
        "strategies": {
            name: {key: {"anchors": []} for key in FROZEN_CHAMPIONS}
            for name in strategies
        }
    }

    result = recommendation(strategies, current)

    assert result["selection_policy"] == "frozen_champion"
    assert result["best_top2_strategy"] == FROZEN_CHAMPIONS["top2"]
    assert result["ranking_top2"][0]["name"] == "challenger"


def test_spread_band_null_differs_from_deprecated_unconstrained_null() -> None:
    actual = frozenset(range(1, 21))

    matched = random_band_expected(actual, 5)
    unconstrained = unconstrained_band_expected(actual, 5)

    assert matched != unconstrained


def test_validate_development_actuals_rejects_predict_raw_disagreement() -> None:
    predict_history = (("2026001", frozenset(range(1, 21)), "2026-01-01"),)
    gated_actuals = {"2026001": set(range(2, 22))}

    with pytest.raises(ValueError, match="predict history disagrees"):
        validate_development_actuals(predict_history, gated_actuals)


def test_read_upstream_decision_accepts_historical_period_field(tmp_path) -> None:
    path = tmp_path / "live_forecast.json"
    path.write_text(
        json.dumps({"period": "2026001", "top_k": [{}, {}, {}]}),
        encoding="utf-8",
    )

    decision = read_upstream_decision(path)

    assert decision.period == "2026001"


def test_read_upstream_decision_rejects_missing_numeric_period(tmp_path) -> None:
    path = tmp_path / "live_forecast.json"
    path.write_text(json.dumps({"top_k": [{}, {}, {}]}), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid upstream-ranker decision"):
        read_upstream_decision(path)
