"""Tests for evaluation/line_calibration.py."""

from __future__ import annotations

import pytest

from co_data_mingpan.constants import KENO8_DRAW_SIZE
from co_data_mingpan.evaluation.calibration import expected_calibration_error
from co_data_mingpan.evaluation.line_calibration import (
    calibrate_line,
    label_vector,
    rank_probability_vector,
    split_train_holdout,
)
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.score_surface import ScoreSurface

NUMBER_COUNT = 80
UNIFORM_PROBABILITY = KENO8_DRAW_SIZE / NUMBER_COUNT


def _source(period: str, ranked: tuple[int, ...], actual: frozenset[int]) -> NumberSource:
    return NumberSource.create(
        name="mingpan_line",
        family="native",
        period=period,
        ranked_numbers=ranked,
        actual_numbers=actual,
    )


def _surface_source(
    period: str,
    actual: frozenset[int],
    *,
    probabilities: tuple[float, ...] | None = None,
    in_sample: bool = False,
) -> NumberSource:
    surface = ScoreSurface(
        source="mingpan_line",
        period=period,
        trained_through=str(int(period) - 1),
        model_hash="synthetic:mingpan_line:v1",
        calibrator_id=f"isotonic:mingpan_line:through_{int(period) - 1}:n200",
        in_sample=in_sample,
        raw_scores=tuple(float(number) for number in range(1, NUMBER_COUNT + 1)),
        probabilities=probabilities or (UNIFORM_PROBABILITY,) * NUMBER_COUNT,
        uncertainty=(0.01,) * NUMBER_COUNT,
        mass_before_projection=float(KENO8_DRAW_SIZE),
    )
    return NumberSource.from_surface(surface, family="native", actual_numbers=actual)


def test_rank_probability_vector_sums_to_draw_size() -> None:
    ranked = tuple(range(1, 81))
    probs = rank_probability_vector(ranked)
    assert pytest.approx(sum(probs), abs=1e-9) == float(KENO8_DRAW_SIZE)


def test_rank_probability_vector_higher_rank_higher_prob() -> None:
    ranked = (7, 13, 1)
    probs = rank_probability_vector(ranked, draw_size=KENO8_DRAW_SIZE)
    assert probs[6] > probs[12] > probs[0]


def test_rank_probability_vector_rejects_zero_draw_size() -> None:
    with pytest.raises(ValueError):
        rank_probability_vector(tuple(range(1, 81)), draw_size=0)


def test_label_vector_marks_actual_positions() -> None:
    labels = label_vector(frozenset({1, 80}))
    assert labels[0] == 1
    assert labels[79] == 1
    assert sum(labels) == 2


def test_split_train_holdout_orders_by_period_int() -> None:
    sources = (
        _source("100", tuple(range(1, 81)), frozenset({1, 2, 3})),
        _source("99", tuple(range(1, 81)), frozenset({4, 5, 6})),
        _source("98", tuple(range(1, 81)), frozenset({7, 8, 9})),
    )
    train, holdout = split_train_holdout(sources, holdout_size=1)
    assert tuple(source.period for source in train) == ("98", "99")
    assert tuple(source.period for source in holdout) == ("100",)


def test_split_train_holdout_excludes_in_sample_surfaces() -> None:
    sources = (
        _surface_source("98", frozenset({1, 2}), in_sample=True),
        _surface_source("99", frozenset({3, 4})),
        _surface_source("100", frozenset({5, 6})),
    )

    train, holdout = split_train_holdout(sources, holdout_size=1)

    assert tuple(source.period for source in train) == ("99",)
    assert tuple(source.period for source in holdout) == ("100",)


def test_split_train_holdout_returns_empty_when_holdout_exceeds_size() -> None:
    sources = (_source("1", tuple(range(1, 81)), frozenset({1, 2})),)
    train, holdout = split_train_holdout(sources, holdout_size=5)
    assert train == () and holdout == ()


def test_split_train_holdout_rejects_non_positive_size() -> None:
    with pytest.raises(ValueError):
        split_train_holdout((), holdout_size=0)


def test_calibrate_line_returns_finite_ece() -> None:
    sources = tuple(
        _source(
            period=str(index),
            ranked=tuple(range(1, 81)),
            actual=frozenset({1 + (index % 80), 2 + (index % 79), 3 + (index % 78)}),
        )
        for index in range(20)
    )
    calibration = calibrate_line(sources, holdout_size=5, bins=4)
    assert calibration is not None
    assert calibration.train_periods == 15
    assert calibration.holdout_periods == 5
    assert calibration.train_ece >= 0.0
    assert calibration.holdout_ece >= 0.0


def test_surface_calibration_hash_changes_with_probabilities() -> None:
    actuals = tuple(frozenset(range(1, 21)) for _ in range(4))
    baseline = tuple(_surface_source(str(100 + index), actual) for index, actual in enumerate(actuals))
    shifted = list((UNIFORM_PROBABILITY,) * NUMBER_COUNT)
    shifted[0] -= 0.01
    shifted[1] += 0.01
    changed = list(baseline)
    changed[0] = _surface_source("100", actuals[0], probabilities=tuple(shifted))

    baseline_result = calibrate_line(baseline, holdout_size=2)
    changed_result = calibrate_line(tuple(changed), holdout_size=2)

    assert baseline_result is not None
    assert changed_result is not None
    assert baseline_result.input_hash != changed_result.input_hash


def test_surface_calibration_reports_upstream_metrics_without_second_calibration() -> None:
    sources = tuple(
        _surface_source(
            str(100 + index),
            frozenset(range(1 + (index % 2), 21 + (index % 2))),
        )
        for index in range(6)
    )
    train, holdout = split_train_holdout(sources, holdout_size=2)
    train_probs = [list(source.surface.probabilities) for source in train if source.surface]
    holdout_probs = [list(source.surface.probabilities) for source in holdout if source.surface]
    train_labels = [label_vector(source.actual_numbers) for source in train]
    holdout_labels = [label_vector(source.actual_numbers) for source in holdout]

    result = calibrate_line(sources, holdout_size=2, bins=4)

    assert result is not None
    assert result.train_ece == pytest.approx(expected_calibration_error(train_probs, train_labels, 4))
    assert result.holdout_ece == pytest.approx(expected_calibration_error(holdout_probs, holdout_labels, 4))
    assert result.train_ece == result.raw_train_ece
    assert result.holdout_ece == result.raw_holdout_ece


def test_calibrate_line_returns_none_when_insufficient() -> None:
    sources = (_source("1", tuple(range(1, 81)), frozenset({1, 2})),)
    assert calibrate_line(sources, holdout_size=5) is None


def test_calibrate_line_isotonic_records_raw_and_calibrated() -> None:
    """Production calibrator records both raw and isotonic-calibrated ECE."""
    import random
    rng = random.Random(7)
    sources = []
    for index in range(80):
        ranked = list(range(1, 81))
        rng.shuffle(ranked)
        actual = frozenset(rng.sample(range(1, 81), 20))
        sources.append(_source(period=str(2026000 + index), ranked=tuple(ranked), actual=actual))
    calibration = calibrate_line(tuple(sources), holdout_size=20, bins=10)
    assert calibration is not None
    assert calibration.calibrator == "isotonic"
    assert calibration.raw_train_ece is not None
    assert calibration.raw_holdout_ece is not None
    assert calibration.holdout_ece >= 0.0
    # Isotonic should produce ECE at least as good as raw on train (it is fit on train).
    assert calibration.train_ece <= calibration.raw_train_ece + 1e-6


def test_calibrate_line_dict_includes_calibrator_metadata() -> None:
    import random
    rng = random.Random(11)
    sources = []
    for index in range(30):
        ranked = list(range(1, 81))
        rng.shuffle(ranked)
        actual = frozenset(rng.sample(range(1, 81), 20))
        sources.append(_source(period=str(2026000 + index), ranked=tuple(ranked), actual=actual))
    calibration = calibrate_line(tuple(sources), holdout_size=10, bins=10)
    payload = calibration.as_dict()
    assert payload["calibrator"] == "isotonic"
    assert "raw_train_ece" in payload
    assert "raw_holdout_ece" in payload
    assert "train_ece" in payload
    assert "holdout_ece" in payload
