"""ScoreSurface protocol: invariants + the ranking-equivalence proof.

迁移的核心安全论证在 ``test_surface_ranking_matches_raw_ranking``:
isotonic 对原始分数单调不减, 而 ``normalized_share`` 是每期内的正线性变换,
所以按 (概率, 原始分, 号码) 排序与按 (原始分, 号码) 排序逐位相同。
接线改动不可能改变任何下游决策 —— 这是"只补管道, 不动策略"的可验证保证。
"""

from __future__ import annotations

import math

import pytest

from co_data_mingpan.constants import KENO8_DRAW_SIZE, KENO8_NUMBERS
from co_data_mingpan.sources.fusion import fuse
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.native_bundle import (
    DATA_SOURCE,
    FUSION_SOURCE,
    FUSION_WEIGHTS,
    MINGPAN_SOURCE,
    RESIDUAL_SOURCE,
    build_fusion_source,
    calibrated_bundle,
)
from co_data_mingpan.sources.native import ranked_numbers
from co_data_mingpan.sources.score_surface import (
    NUMBER_COUNT,
    ScoreSurface,
    normalized_share,
    project_to_draw_mass,
    ranked_from_raw,
    score_vector,
)
from co_data_mingpan.sources.surface_calibration import (
    MIN_CALIBRATION_PERIODS,
    RawLine,
    calibrate_history,
    calibrate_target,
    fit_calibrator,
)

UNIFORM_PROBABILITY = KENO8_DRAW_SIZE / NUMBER_COUNT
SYNTHETIC_MODEL_HASH = "synthetic-score-model-v1"


def uniform_surface(**overrides: object) -> ScoreSurface:
    payload: dict[str, object] = {
        "source": "unit_line",
        "period": "2026001",
        "trained_through": "2026000",
        "model_hash": SYNTHETIC_MODEL_HASH,
        "calibrator_id": "isotonic:unit_line:through_2026000:n200",
        "in_sample": False,
        "raw_scores": tuple(float(number) for number in KENO8_NUMBERS),
        "probabilities": (UNIFORM_PROBABILITY,) * NUMBER_COUNT,
        "uncertainty": (0.01,) * NUMBER_COUNT,
        "mass_before_projection": float(KENO8_DRAW_SIZE),
    }
    payload.update(overrides)
    return ScoreSurface(**payload)  # type: ignore[arg-type]


def synthetic_lines(source: str, count: int, *, seed: int = 7) -> list[RawLine]:
    """Deterministic pseudo-history: 分数与开奖弱相关 (按分数加权抽 20 个), 贴近真实线的信噪比。"""
    lines: list[RawLine] = []
    state = seed
    for index in range(count):
        scores, state = _pseudo_scores(state)
        drawn, state = _weighted_draw(scores, state)
        lines.append(
            RawLine(
                source=source,
                period=f"{2020000 + index}",
                order=index,
                scores=score_vector(scores),
                actual=drawn,
                model_hash=f"synthetic:{source}:v1",
            )
        )
    return lines


def _pseudo_scores(state: int) -> tuple[dict[int, float], int]:
    scores: dict[int, float] = {}
    for number in KENO8_NUMBERS:
        state = (state * 1103515245 + 12345) % 2147483648
        scores[number] = 1.0 + (state % 1000) / 1000.0
    return scores, state


def _weighted_draw(scores: dict[int, float], state: int) -> tuple[frozenset[int], int]:
    remaining = list(KENO8_NUMBERS)
    picked: list[int] = []
    for _ in range(KENO8_DRAW_SIZE):
        state = (state * 1103515245 + 12345) % 2147483648
        threshold = (state / 2147483648.0) * sum(scores[number] for number in remaining)
        picked.append(_pick(remaining, scores, threshold))
        remaining.remove(picked[-1])
    return frozenset(picked), state


def _pick(remaining: list[int], scores: dict[int, float], threshold: float) -> int:
    accumulated = 0.0
    for number in remaining:
        accumulated += scores[number]
        if accumulated >= threshold:
            return number
    return remaining[-1]


def test_probability_mass_is_the_draw_size() -> None:
    surface = uniform_surface()
    assert sum(surface.probabilities) == pytest.approx(KENO8_DRAW_SIZE, abs=1e-9)


def test_surface_serialization_preserves_model_identity_and_raw_scores() -> None:
    payload = uniform_surface().as_dict()

    assert payload["model_hash"] == SYNTHETIC_MODEL_HASH
    assert payload["calibrator_id"] != payload["model_hash"]
    assert len(payload["raw_scores"]) == NUMBER_COUNT


def test_surface_requires_distinct_model_and_calibrator_identities() -> None:
    with pytest.raises(ValueError, match="distinct identities"):
        uniform_surface(model_hash="same", calibrator_id="same")


def test_probability_mass_violation_raises() -> None:
    with pytest.raises(ValueError, match="probability mass"):
        uniform_surface(probabilities=(0.1,) * NUMBER_COUNT)


def test_out_of_range_probability_raises_instead_of_clipping() -> None:
    probabilities = [UNIFORM_PROBABILITY] * NUMBER_COUNT
    probabilities[0] = -0.5      # -0.75
    probabilities[1] = 1.05      # +0.80
    probabilities[2] = 0.20      # -0.05  → 总质量仍是 20, 只有边界被违反
    with pytest.raises(ValueError, match="outside"):
        uniform_surface(probabilities=tuple(probabilities))


def test_width_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="must cover"):
        uniform_surface(uncertainty=(0.01,) * (NUMBER_COUNT - 1))


def test_negative_uncertainty_raises() -> None:
    with pytest.raises(ValueError, match="negative uncertainty"):
        uniform_surface(uncertainty=(-1e-9,) + (0.01,) * (NUMBER_COUNT - 1))


def test_score_vector_reports_missing_numbers() -> None:
    with pytest.raises(ValueError, match="missing numbers"):
        score_vector({number: 1.0 for number in KENO8_NUMBERS if number != 40})


def test_normalized_share_is_scale_free() -> None:
    scores = [float(number) for number in KENO8_NUMBERS]
    scaled = [value * 31.5 for value in scores]
    assert normalized_share(scores) == pytest.approx(normalized_share(scaled), abs=1e-12)
    assert sum(normalized_share(scores)) == pytest.approx(KENO8_DRAW_SIZE, abs=1e-9)


def test_normalized_share_refuses_all_zero_vector() -> None:
    with pytest.raises(ValueError, match="all-zero"):
        normalized_share([0.0] * NUMBER_COUNT)


def test_projection_is_order_preserving_and_hits_the_mass() -> None:
    values = [0.9] * 30 + [0.05] * 50
    projected = project_to_draw_mass(values)
    assert sum(projected) == pytest.approx(KENO8_DRAW_SIZE, abs=1e-9)
    assert all(0.0 <= value <= 1.0 for value in projected)
    for left in range(NUMBER_COUNT):
        for right in range(NUMBER_COUNT):
            if values[left] > values[right]:
                assert projected[left] >= projected[right]


def test_projection_lifts_an_under_massed_calibrator_without_breaking_the_ceiling() -> None:
    values = [0.9] * 5 + [0.05] * 75          # mass 8.25, 按比例缩放会把 0.9 推到 2.18
    projected = project_to_draw_mass(values)
    assert sum(projected) == pytest.approx(KENO8_DRAW_SIZE, abs=1e-9)
    assert max(projected) <= 1.0


def test_projection_rejects_a_wrong_width_vector() -> None:
    with pytest.raises(ValueError, match="expected"):
        project_to_draw_mass([0.25] * (NUMBER_COUNT - 1))


def test_surface_ranking_matches_raw_ranking() -> None:
    """校准后的排名 ≡ 旧实现的排名 (含并列段与全同分退化)。"""
    lines = synthetic_lines("fusion_line", MIN_CALIBRATION_PERIODS + 40)
    for surface, line in zip(calibrate_history("fusion_line", lines), lines):
        legacy = ranked_numbers({number: line.scores[number - 1] for number in KENO8_NUMBERS})
        assert surface.ranked_numbers == legacy
        assert surface.ranked_numbers == ranked_from_raw(line.scores)


def test_calibrated_history_holds_the_mass_invariant() -> None:
    lines = synthetic_lines("data_line", MIN_CALIBRATION_PERIODS + 30)
    surfaces = calibrate_history("data_line", lines)
    assert len(surfaces) == len(lines)
    for surface in surfaces:
        assert sum(surface.probabilities) == pytest.approx(KENO8_DRAW_SIZE, abs=1e-6)
        assert all(0.0 <= value <= 1.0 for value in surface.probabilities)


def test_warmup_periods_are_flagged_in_sample() -> None:
    lines = synthetic_lines("mingpan_line", MIN_CALIBRATION_PERIODS + 30)
    surfaces = calibrate_history("mingpan_line", lines)
    assert [surface.in_sample for surface in surfaces[:MIN_CALIBRATION_PERIODS]] == [True] * MIN_CALIBRATION_PERIODS
    assert not any(surface.in_sample for surface in surfaces[MIN_CALIBRATION_PERIODS:])


def test_calibrator_never_trains_on_or_past_the_target_period() -> None:
    lines = synthetic_lines("fusion_line", MIN_CALIBRATION_PERIODS + 150)
    for surface in calibrate_history("fusion_line", lines)[MIN_CALIBRATION_PERIODS:]:
        assert int(surface.trained_through) < int(surface.period)


def test_thin_history_yields_no_surface_instead_of_a_fake_one() -> None:
    lines = synthetic_lines("data_line", MIN_CALIBRATION_PERIODS - 1)
    assert calibrate_history("data_line", lines) == ()
    assert calibrate_target("data_line", lines, lines[-1]) is None


def test_calibrator_sorts_history_before_walk_forward_fitting() -> None:
    lines = synthetic_lines("fusion_line", MIN_CALIBRATION_PERIODS + 5)
    shuffled = tuple(reversed(lines))

    surfaces = calibrate_history("fusion_line", shuffled)
    target = RawLine(
        "fusion_line",
        "2099999",
        0,
        lines[-1].scores,
        frozenset(),
        "synthetic:fusion_line:v1",
    )
    target_surface = calibrate_target("fusion_line", shuffled, target)

    assert tuple(surface.period for surface in surfaces) == tuple(line.period for line in lines)
    assert all(
        int(surface.trained_through) < int(surface.period)
        for surface in surfaces[MIN_CALIBRATION_PERIODS:]
    )
    assert target_surface is not None
    assert target_surface.trained_through == lines[-1].period


def test_calibrator_rejects_duplicate_periods() -> None:
    lines = synthetic_lines("fusion_line", MIN_CALIBRATION_PERIODS)
    duplicate = RawLine(
        source="fusion_line",
        period=lines[-1].period,
        order=len(lines),
        scores=lines[-1].scores,
        actual=lines[-1].actual,
        model_hash="synthetic:fusion_line:v1",
    )

    with pytest.raises(ValueError, match="duplicate periods"):
        calibrate_history("fusion_line", (*lines, duplicate))
    with pytest.raises(ValueError, match="duplicate periods"):
        calibrate_target("fusion_line", (*lines, duplicate), lines[-1])


def test_unsettled_target_is_calibrated_out_of_sample() -> None:
    history = synthetic_lines("fusion_line", MIN_CALIBRATION_PERIODS + 10)
    target = RawLine(
        source="fusion_line",
        period="2099999",
        order=0,
        scores=history[-1].scores,
        actual=frozenset(),
        model_hash="synthetic:fusion_line:v1",
    )
    surface = calibrate_target("fusion_line", history, target)
    assert surface is not None
    assert not surface.in_sample
    assert surface.trained_through == history[-1].period
    assert sum(surface.probabilities) == pytest.approx(KENO8_DRAW_SIZE, abs=1e-6)


def test_unsettled_line_has_no_labels() -> None:
    line = RawLine(
        source="x",
        period="1",
        order=0,
        scores=(1.0,) * NUMBER_COUNT,
        actual=frozenset(),
        model_hash="synthetic:x:v1",
    )
    with pytest.raises(ValueError, match="no labels"):
        line.labels()


def test_uncertainty_is_a_binomial_standard_error() -> None:
    lines = synthetic_lines("fusion_line", MIN_CALIBRATION_PERIODS)
    calibrator = fit_calibrator("fusion_line", lines)
    surface = calibrator.transform(lines[-1], in_sample=True)
    assert all(value > 0.0 for value in surface.uncertainty)
    ceiling = math.sqrt(0.25 / 1.0)
    assert max(surface.uncertainty) <= ceiling


def test_fusion_accepts_independently_refitted_surfaces() -> None:
    mingpan = uniform_surface(
        source=MINGPAN_SOURCE,
        trained_through="2026000",
        calibrator_id="isotonic:mingpan_line:through_2026000:n200",
    )
    data = uniform_surface(
        source=DATA_SOURCE,
        trained_through="2025999",
        calibrator_id="isotonic:data_line:through_2025999:n200",
    )

    surface = fuse((mingpan, data), FUSION_WEIGHTS, source=FUSION_SOURCE)

    assert surface.trained_through == "2026000"
    assert surface.calibrator_id.startswith("logit_fusion:")


def test_fusion_rejects_mixed_target_periods() -> None:
    mingpan = uniform_surface(source=MINGPAN_SOURCE, period="2026001")
    data = uniform_surface(source=DATA_SOURCE, period="2026002")

    with pytest.raises(ValueError, match="mixed periods"):
        fuse((mingpan, data), FUSION_WEIGHTS, source=FUSION_SOURCE)


def test_fusion_model_identity_excludes_target_and_calibrator_identity() -> None:
    first = _fusion_source_for_identity("2026001", "calibrator-a")
    second = _fusion_source_for_identity("2026002", "calibrator-b")

    assert first.metadata["model_hash"] == second.metadata["model_hash"]
    assert first.metadata["calibrator_hash"] != second.metadata["calibrator_hash"]
    assert first.metadata["target_period"] != second.metadata["target_period"]


def _fusion_source_for_identity(period: str, calibrator_suffix: str) -> NumberSource:
    left = NumberSource.from_surface(
        uniform_surface(
            source=MINGPAN_SOURCE,
            period=period,
            model_hash="model-mingpan",
            calibrator_id=f"isotonic:mingpan:{calibrator_suffix}",
        ),
        family="native",
        actual_numbers=frozenset(),
        metadata={"producer_id": "mingpan", "model_hash": "model-mingpan"},
    )
    right = NumberSource.from_surface(
        uniform_surface(
            source=DATA_SOURCE,
            period=period,
            model_hash="model-data",
            calibrator_id=f"isotonic:data:{calibrator_suffix}",
        ),
        family="native",
        actual_numbers=frozenset(),
        metadata={"producer_id": "data", "model_hash": "model-data"},
    )
    return build_fusion_source(left, right)


def test_native_bundle_fuses_calibrated_base_surfaces_in_logit_space() -> None:
    mingpan = synthetic_lines(MINGPAN_SOURCE, MIN_CALIBRATION_PERIODS + 10, seed=7)
    data = synthetic_lines(DATA_SOURCE, MIN_CALIBRATION_PERIODS + 10, seed=11)
    target = (
        RawLine(MINGPAN_SOURCE, "2099999", 0, mingpan[-1].scores, frozenset(), f"synthetic:{MINGPAN_SOURCE}:v1"),
        RawLine(DATA_SOURCE, "2099999", 1, data[-1].scores, frozenset(), f"synthetic:{DATA_SOURCE}:v1"),
    )
    bundle = calibrated_bundle(historical=(*mingpan, *data), current=target)
    by_name = {source.name: source for source in bundle.current}

    mingpan_surface = by_name[MINGPAN_SOURCE].surface
    data_surface = by_name[DATA_SOURCE].surface
    assert mingpan_surface is not None
    assert data_surface is not None
    expected = fuse(
        (mingpan_surface, data_surface),
        FUSION_WEIGHTS,
        source=FUSION_SOURCE,
    )
    assert by_name[FUSION_SOURCE].surface == expected
    assert by_name[RESIDUAL_SOURCE].surface is not None
    assert sum(by_name[RESIDUAL_SOURCE].surface.probabilities) == pytest.approx(
        KENO8_DRAW_SIZE,
        abs=1e-6,
    )


def test_native_bundle_exposes_uncalibrated_fusion_without_fake_surface() -> None:
    mingpan = synthetic_lines(MINGPAN_SOURCE, MIN_CALIBRATION_PERIODS - 1, seed=7)
    data = synthetic_lines(DATA_SOURCE, MIN_CALIBRATION_PERIODS - 1, seed=11)
    target = (
        RawLine(MINGPAN_SOURCE, "2099999", 0, mingpan[-1].scores, frozenset(), f"synthetic:{MINGPAN_SOURCE}:v1"),
        RawLine(DATA_SOURCE, "2099999", 1, data[-1].scores, frozenset(), f"synthetic:{DATA_SOURCE}:v1"),
    )
    bundle = calibrated_bundle(historical=(*mingpan, *data), current=target)
    by_name = {source.name: source for source in bundle.current}

    assert by_name[FUSION_SOURCE].surface is None
    assert by_name[RESIDUAL_SOURCE].surface is None
    assert set(bundle.uncalibrated_lines()) == {
        MINGPAN_SOURCE,
        DATA_SOURCE,
        FUSION_SOURCE,
        RESIDUAL_SOURCE,
    }


def test_number_source_from_surface_keeps_the_derived_ranking() -> None:
    surface = uniform_surface()
    source = NumberSource.from_surface(surface, family="native", actual_numbers=frozenset({1, 2}))
    assert source.name == surface.source
    assert source.period == surface.period
    assert source.ranked_numbers == surface.ranked_numbers
    assert source.surface is surface


def test_number_source_without_surface_is_explicit() -> None:
    source = NumberSource.create(name="x", family="native", period="1", ranked_numbers=[3, 1, 2])
    assert source.surface is None
