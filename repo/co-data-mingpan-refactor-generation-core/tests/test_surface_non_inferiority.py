from __future__ import annotations

from co_data_mingpan.constants import KENO8_NUMBERS
from co_data_mingpan.evaluation.non_inferiority import MIN_FORWARD_PERIODS
from co_data_mingpan.evaluation.surface_non_inferiority import build_report
from co_data_mingpan.sources.fusion import rank_fusion_v0
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.native_bundle import (
    DATA_SOURCE,
    FUSION_SOURCE,
    MINGPAN_SOURCE,
    RESIDUAL_SOURCE,
    residual_scores_from_ranking,
)
from co_data_mingpan.sources.score_surface import ScoreSurface, normalized_share, project_to_draw_mass


def _surface(source: str, period: str, scores: tuple[float, ...]) -> NumberSource:
    surface = ScoreSurface(
        source=source,
        period=period,
        trained_through=str(int(period) - 1),
        model_hash=f"synthetic:{source}:v1",
        calibrator_id=f"isotonic:{source}:through_{int(period) - 1}",
        in_sample=False,
        raw_scores=scores,
        probabilities=project_to_draw_mass(normalized_share(scores)),
        uncertainty=(0.01,) * len(KENO8_NUMBERS),
        mass_before_projection=20.0,
    )
    actual = frozenset(KENO8_NUMBERS[:20])
    return NumberSource.from_surface(surface, family="native", actual_numbers=actual)


def _period_sources(period: str) -> tuple[NumberSource, ...]:
    mingpan_scores = tuple(float(number) for number in KENO8_NUMBERS)
    data_scores = tuple(float(81 - number) for number in KENO8_NUMBERS)
    fusion_map = rank_fusion_v0(
        dict(enumerate(mingpan_scores, start=1)),
        dict(enumerate(data_scores, start=1)),
        0.45,
        0.55,
    )
    fusion_scores = tuple(fusion_map[number] for number in KENO8_NUMBERS)
    fusion_ranking = tuple(sorted(fusion_map, key=lambda number: (-fusion_map[number], number)))
    residual_scores = residual_scores_from_ranking(fusion_ranking)
    return (
        _surface(MINGPAN_SOURCE, period, mingpan_scores),
        _surface(DATA_SOURCE, period, data_scores),
        _surface(FUSION_SOURCE, period, fusion_scores),
        _surface(RESIDUAL_SOURCE, period, residual_scores),
    )


def test_report_uses_only_development_periods_and_stays_shadow() -> None:
    development = tuple(str(2027000 + index) for index in range(MIN_FORWARD_PERIODS))
    locked = "2027999"
    sources = tuple(
        source
        for period in (*development, locked)
        for source in _period_sources(period)
    )

    report = build_report(
        sources,
        development_periods=development,
        target_period="2028000",
        lockbox_periods=(locked,),
    )

    assert report["promotion_eligible"] is False
    assert report["evidence_status"] == "shadow"
    assert report["lockbox_periods"] == [locked]
    for result in report["sources"].values():
        assert len(result["periods"]) == MIN_FORWARD_PERIODS
        assert locked not in result["periods"]
