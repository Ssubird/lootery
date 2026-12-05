"""Tests for Stage35b backbone comparison helpers."""

from __future__ import annotations

from experiments.stage35b_downstream_xuan5 import compare


def report(delta: float) -> dict[str, object]:
    summary = {
        "base": {metric: 1.0 for metric in compare.METRICS},
        "augmented": {metric: 1.0 + delta for metric in compare.METRICS},
        "delta": {metric: delta for metric in compare.METRICS},
    }
    return {"event_count": 10, "summary": summary}


def test_verdict_requires_all_metrics_to_tie_or_beat() -> None:
    rows = [compare.metric_row(metric, report(0.1), report(0.2)) for metric in compare.METRICS]
    assert compare.verdict(rows)["candidate_dominates_delta_table"] is True


def test_verdict_rejects_one_metric_regression() -> None:
    rows = [compare.metric_row(metric, report(0.1), report(0.2)) for metric in compare.METRICS]
    rows[0]["delta_vs_baseline_delta"] = -0.01
    assert compare.verdict(rows)["candidate_dominates_delta_table"] is False
