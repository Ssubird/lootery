from __future__ import annotations

from co_data_mingpan.evaluation.non_inferiority import (
    MIN_FORWARD_PERIODS,
    NON_INFERIORITY_MARGIN,
    SourcePeriodMetric,
    evaluate_source,
    evaluate_sources,
)


def rows(delta: float, count: int = MIN_FORWARD_PERIODS) -> tuple[SourcePeriodMetric, ...]:
    return tuple(
        SourcePeriodMetric(str(2027000 + index), 3.0 + delta, 3.0)
        for index in range(1, count + 1)
    )


def test_non_inferiority_requires_ci_above_preregistered_margin() -> None:
    result = evaluate_source("fusion_line", rows(-0.04))

    assert result.margin == NON_INFERIORITY_MARGIN
    assert result.ci95[0] > NON_INFERIORITY_MARGIN
    assert result.passed
    assert result.decision == "non_inferior"
    assert result.sampling_unit == "period"


def test_positive_mean_cannot_bypass_forward_period_requirement() -> None:
    result = evaluate_source("fusion_line", rows(0.5, MIN_FORWARD_PERIODS - 1))

    assert result.mean_delta > 0
    assert not result.passed
    assert result.decision == "observation_only"


def test_non_inferiority_requires_exact_four_source_set() -> None:
    required = ("mingpan_line", "data_line", "fusion_line", "residual_attention_reference")
    result = evaluate_sources(
        {source: rows(0.0) for source in required},
        required_sources=required,
    )

    assert tuple(result) == required
    assert all(row.passed for row in result.values())
