from __future__ import annotations

from co_data_mingpan.evaluation.evidence_guard import (
    bootstrap_delta_ci,
    evidence_report,
    placebo_transform,
    xuan5_single_roi,
)
from co_data_mingpan.evaluation.rank_policy import (
    DynamicFrontDepthConfig,
    build_dynamic_front_events,
    merge_front,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent


def event(period: int, model: str, ranked, actual) -> RankingEvent:
    return RankingEvent(str(period), model, tuple(ranked), frozenset(actual))


def sample_events():
    rows = []
    for idx in range(1, 80):
        actual = {1, 2, 3, 4, 5, 21, 22, 23, 24, 25, 41, 42, 43, 44, 45, 61, 62, 63, 64, 65}
        rows.append(event(idx, "gpt_data", list(range(1, 81)), actual))
        rows.append(event(idx, "source_gate", [1, 2, 3, 4, 5, *range(80, 5, -1)], actual))
    return rows


def test_merge_front_keeps_unique_and_fills_all_numbers():
    merged = merge_front([5, 4, 3, 2, 1], [1, 2, 6, 7, 8], 3)
    assert merged[:6] == (5, 4, 3, 1, 2, 6)
    assert len(merged) == 80
    assert len(set(merged)) == 80


def test_dynamic_front_depth_builds_events_without_future_leakage():
    rows = sample_events()
    by_name = {
        "gpt_data": tuple(row for row in rows if row.model == "gpt_data"),
        "source_gate": tuple(row for row in rows if row.model == "source_gate"),
    }
    dynamic, decisions = build_dynamic_front_events(
        by_name,
        config=DynamicFrontDepthConfig(min_history=5, gate_top8_lift_threshold=0.0, output_model="dynamic"),
    )
    assert len(dynamic) == 79
    assert len(decisions) == 79
    assert dynamic[-1].model == "dynamic"
    assert set(decision.depth for decision in decisions[-10:]) <= {0, 5, 8, 12}


def test_evidence_guard_bootstrap_and_roi():
    rows = sample_events()
    ci = bootstrap_delta_ci(rows, "source_gate", "gpt_data", 5, rounds=50)
    assert ci["n"] == 79
    assert ci["observed_mean"] >= 0
    roi = xuan5_single_roi([row for row in rows if row.model == "source_gate"], multiplier=5)
    assert roi["hit5_count"] == 79
    assert roi["roi"] > 0


def test_placebo_and_report_are_deterministic():
    rows = sample_events()
    placebo = placebo_transform(rows, mode="label_shuffle", seed=7)
    assert len(placebo) == len(rows)
    report = evidence_report(rows, models=("gpt_data", "source_gate"), placebo_modes=("label_shuffle",))
    assert "last240" in report["windows"]
    assert "label_shuffle" in report["placebo"]
