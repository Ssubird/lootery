"""Tests for Stage36 rolling hit4+ cadence confidence."""

from __future__ import annotations

from experiments.stage36_rolling_hit4_confidence import run as stage36


def row(period: int, policy: str, hits: int, gross: float = 0.0) -> dict[str, object]:
    return {
        "period": str(2026000 + period),
        "policy": policy,
        "stake": 10.0,
        "gross_prize": gross,
        "hit5_gross": 0.0,
        "hits": hits,
    }


def test_block_cadence_uses_non_overlapping_windows() -> None:
    flags = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    assert stage36.rolling_cadence(flags, 5) == [1, 0, 0, 0, 0, 0]
    assert stage36.non_overlapping_blocks(flags, 5) == [1, 0]


def test_policy_cadence_report_prefers_regular_hit4plus() -> None:
    steady = [row(index, "steady", 4 if index in {1, 6} else 2, gross=20.0) for index in range(1, 11)]
    sparse = [row(index, "sparse", 4 if index == 1 else 2, gross=20.0) for index in range(1, 11)]
    args = stage36.Args(
        rows=stage36.DEFAULT_ROWS,
        output_dir=stage36.DEFAULT_OUTPUT_DIR,
        policies=("steady", "sparse"),
        recent_windows=(10,),
        cadence=5,
        confidence_z=1.64,
        main_policy="sparse",
        exploration_policy="steady",
    )
    reports = {
        "steady": stage36.policy_window_report(steady, args),
        "sparse": stage36.policy_window_report(sparse, args),
    }
    ranked = stage36.ranking(reports)
    assert ranked[0]["policy"] == "steady"
    assert ranked[0]["last60_block5_rate"] == 1.0


def test_recommendation_requires_roi_gate_for_promotion() -> None:
    ranked = [
        {
            "policy": "winner",
            "last60_block5_wilson_lower": 0.4,
            "last60_roi_no_hit5": -0.2,
        },
        {
            "policy": "main",
            "last60_block5_wilson_lower": 0.1,
            "last60_roi_no_hit5": 0.0,
        },
    ]
    args = stage36.Args(
        rows=stage36.DEFAULT_ROWS,
        output_dir=stage36.DEFAULT_OUTPUT_DIR,
        policies=("winner", "main"),
        recent_windows=(10,),
        cadence=5,
        confidence_z=1.64,
        main_policy="main",
        exploration_policy="winner",
    )
    assert stage36.recommendation(ranked, args)["selected_policy"] == "main"
