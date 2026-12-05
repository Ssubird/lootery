"""Assemble calibrated native sources from raw line scores.

职责分离: ``native`` 负责打分, 这里负责把分数交给 walk-forward 校准层,
再包装成 ``NumberSource``。校准按 source line 分组独立进行 —— 命盘线和数据线的
分数含义不同, 共用一个 isotonic 会互相污染。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.sources.fusion import fuse
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.score_surface import ScoreSurface, ranked_from_raw
from co_data_mingpan.sources.surface_calibration import RawLine, calibrate_history, calibrate_target

NATIVE_FAMILY = "native"
MINGPAN_SOURCE = "mingpan_line"
DATA_SOURCE = "data_line"
FUSION_SOURCE = "fusion_line"
RESIDUAL_SOURCE = "residual_attention_reference"
FUSION_WEIGHTS = {MINGPAN_SOURCE: 0.45, DATA_SOURCE: 0.55}
RESIDUAL_BASE_WEIGHT = 0.35
RESIDUAL_OFFSET_ONE_WEIGHT = 1.1
RESIDUAL_OFFSET_TWO_WEIGHT = 0.45
RESIDUAL_TOP_SIZE = 12


@dataclass(frozen=True)
class NativeBundle:
    current: tuple[NumberSource, ...]
    historical: tuple[NumberSource, ...]

    def uncalibrated_lines(self) -> tuple[str, ...]:
        """没有可信概率的线 (历史不足以走 walk-forward 校准), 供上层如实上报。"""
        return tuple(
            sorted({source.name for source in (*self.current, *self.historical) if source.surface is None})
        )


def calibrated_bundle(*, historical: Sequence[RawLine], current: Sequence[RawLine]) -> NativeBundle:
    history_by_source = group_by_source(historical)
    base_historical = historical_sources(history_by_source, historical)
    base_current = current_sources(history_by_source, current)
    fused_historical = assemble_historical_sources(base_historical)
    fused_current = assemble_period_sources(base_current)
    residual_history = residual_lines(fused_historical, require_surface=False)
    residual_current = residual_lines(fused_current, require_surface=False)
    calibrated_residual_history = residual_lines(fused_historical, require_surface=True)
    calibrated_residual_current = residual_lines(fused_current, require_surface=True)
    residual_by_source = group_by_source(calibrated_residual_history)
    return NativeBundle(
        current=merge_sources(
            fused_current,
            merge_residual_sources(
                residual_current,
                current_sources(residual_by_source, calibrated_residual_current),
            ),
        ),
        historical=merge_sources(
            fused_historical,
            merge_residual_sources(
                residual_history,
                historical_sources(residual_by_source, calibrated_residual_history),
            ),
        ),
    )


def assemble_historical_sources(sources: Sequence[NumberSource]) -> tuple[NumberSource, ...]:
    by_period: dict[str, list[NumberSource]] = defaultdict(list)
    period_order: list[str] = []
    for source in sources:
        if source.period not in by_period:
            period_order.append(source.period)
        by_period[source.period].append(source)
    return tuple(
        derived
        for period in period_order
        for derived in assemble_period_sources(by_period[period])
    )


def assemble_period_sources(sources: Sequence[NumberSource]) -> tuple[NumberSource, ...]:
    base = tuple(sources)
    by_name = {source.name: source for source in base}
    left = by_name.get(MINGPAN_SOURCE)
    right = by_name.get(DATA_SOURCE)
    if left is None or right is None:
        return base
    fusion_source = build_fusion_source(left, right)
    return (*base, fusion_source)


def build_fusion_source(left: NumberSource, right: NumberSource) -> NumberSource:
    if left.surface is None or right.surface is None:
        return uncalibrated_fusion(left, right)
    fusion_surface = fuse(
        (left.surface, right.surface),
        FUSION_WEIGHTS,
        source=FUSION_SOURCE,
    )
    return NumberSource.from_surface(
        fusion_surface,
        family=NATIVE_FAMILY,
        actual_numbers=left.actual_numbers,
        metadata=fusion_metadata(left, right, fusion_surface),
    )


def fusion_metadata(
    left: NumberSource,
    right: NumberSource,
    surface: ScoreSurface,
) -> dict[str, object]:
    upstream = [upstream_identity(left), upstream_identity(right)]
    fusion_config = {
        "algorithm": "logit_space_weighted_mean",
        "weights": FUSION_WEIGHTS,
        "upstream": upstream,
    }
    return {
        "producer_id": "logit_fusion",
        "model_hash": surface.model_hash,
        "calibrator_hash": surface.calibrator_id,
        "target_period": surface.period,
        "selection_independent": True,
        "upstream_producers": upstream,
    }


def upstream_identity(source: NumberSource) -> dict[str, str]:
    metadata = dict(source.metadata or {})
    return {
        key: str(metadata[key])
        for key in ("producer_id", "model_hash", "config_hash")
        if metadata.get(key) is not None
    }


def canonical_identity(payload: object) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def uncalibrated_fusion(left: NumberSource, right: NumberSource) -> NumberSource:
    raw_scores = tuple(
        FUSION_WEIGHTS[MINGPAN_SOURCE] * left_rank
        + FUSION_WEIGHTS[DATA_SOURCE] * right_rank
        for left_rank, right_rank in zip(
            ranked_scores(left.ranked_numbers),
            ranked_scores(right.ranked_numbers),
        )
    )
    return NumberSource.create(
        name=FUSION_SOURCE,
        family=NATIVE_FAMILY,
        period=left.period,
        ranked_numbers=ranked_from_raw(raw_scores),
        actual_numbers=left.actual_numbers,
    )


def ranked_scores(numbers: Sequence[int]) -> tuple[float, ...]:
    ranks = {
        number: float(len(numbers) - index)
        for index, number in enumerate(numbers)
    }
    return tuple(
        ranks.get(number, 0.0)
        for number in range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1)
    )


def residual_lines(
    sources: Sequence[NumberSource],
    *,
    require_surface: bool,
) -> tuple[RawLine, ...]:
    lines: list[RawLine] = []
    for index, source in enumerate(sources):
        if source.name != FUSION_SOURCE:
            continue
        if require_surface and source.surface is None:
            continue
        metadata = {
            "producer_id": "residual_attention",
            "model_hash": canonical_identity({
                "transformation": "residual_attention",
                "weights": {
                    "base": RESIDUAL_BASE_WEIGHT,
                    "offset_one": RESIDUAL_OFFSET_ONE_WEIGHT,
                    "offset_two": RESIDUAL_OFFSET_TWO_WEIGHT,
                },
                "upstream": upstream_identity(source),
            }),
            "target_period": source.period,
            "selection_independent": True,
        }
        lines.append(RawLine(
            source=RESIDUAL_SOURCE,
            period=source.period,
            order=index,
            scores=residual_scores_from_source(source),
            actual=source.actual_numbers,
            model_hash=str(metadata["model_hash"]),
            metadata=metadata,
        ))
    return tuple(lines)


def merge_residual_sources(
    raw_lines: Sequence[RawLine],
    calibrated: Sequence[NumberSource],
) -> tuple[NumberSource, ...]:
    calibrated_by_period = {source.period: source for source in calibrated}
    return tuple(
        calibrated_by_period.get(line.period) or to_source(line, None)
        for line in raw_lines
    )


def residual_scores_from_source(source: NumberSource) -> tuple[float, ...]:
    if source.surface is not None:
        return residual_scores(source.surface)
    return residual_scores_from_ranking(source.ranked_numbers)


def residual_scores_from_ranking(numbers: Sequence[int]) -> tuple[float, ...]:
    scores = [0.0] * (KENO8_MAX_NUMBER - KENO8_MIN_NUMBER + 1)
    ranks = ranked_scores(numbers)
    for number in numbers[:RESIDUAL_TOP_SIZE]:
        add_residual_weight(scores, number, ranks[number - 1])
    return tuple(scores)


def add_residual_weight(scores: list[float], number: int, strength: float) -> None:
    scores[number - 1] += strength * RESIDUAL_BASE_WEIGHT
    for offset, weight in (
        (1, RESIDUAL_OFFSET_ONE_WEIGHT),
        (2, RESIDUAL_OFFSET_TWO_WEIGHT),
    ):
        for candidate in (number - offset, number + offset):
            if KENO8_MIN_NUMBER <= candidate <= KENO8_MAX_NUMBER:
                scores[candidate - 1] += strength * weight


def merge_sources(
    primary: Sequence[NumberSource],
    residual: Sequence[NumberSource],
) -> tuple[NumberSource, ...]:
    residual_by_period = {source.period: source for source in residual}
    merged: list[NumberSource] = []
    for source in primary:
        merged.append(source)
        if source.name == FUSION_SOURCE and source.period in residual_by_period:
            merged.append(residual_by_period[source.period])
    return tuple(merged)


def residual_scores(surface: ScoreSurface) -> tuple[float, ...]:
    scores = [0.0] * len(surface.probabilities)
    for number in surface.top(RESIDUAL_TOP_SIZE):
        add_residual_weight(scores, number, surface.probabilities[number - 1])
    return tuple(scores)


def group_by_source(lines: Sequence[RawLine]) -> dict[str, tuple[RawLine, ...]]:
    grouped: dict[str, list[RawLine]] = defaultdict(list)
    for line in lines:
        grouped[line.source].append(line)
    return {name: tuple(group) for name, group in grouped.items()}


def historical_sources(
    history_by_source: dict[str, tuple[RawLine, ...]],
    lines: Sequence[RawLine],
) -> tuple[NumberSource, ...]:
    surfaces: dict[tuple[str, str], ScoreSurface] = {}
    for name, group in history_by_source.items():
        for surface in calibrate_history(name, group):
            surfaces[(name, surface.period)] = surface
    return tuple(to_source(line, surfaces.get((line.source, line.period))) for line in lines)


def current_sources(
    history_by_source: dict[str, tuple[RawLine, ...]],
    lines: Sequence[RawLine],
) -> tuple[NumberSource, ...]:
    return tuple(
        to_source(line, calibrate_target(line.source, history_by_source.get(line.source, ()), line))
        for line in lines
    )


def to_source(line: RawLine, surface: ScoreSurface | None) -> NumberSource:
    if surface is None:
        return NumberSource.create(
            name=line.source,
            family=NATIVE_FAMILY,
            period=line.period,
            ranked_numbers=ranked_from_raw(line.scores),
            actual_numbers=line.actual,
            metadata=line.metadata,
        )
    return NumberSource.from_surface(
        surface,
        family=NATIVE_FAMILY,
        actual_numbers=line.actual,
        metadata=surface_metadata(line, surface),
    )


def surface_metadata(
    line: RawLine,
    surface: ScoreSurface,
) -> dict[str, object]:
    metadata = dict(line.metadata or {})
    metadata.update(
        {
            "model_hash": surface.model_hash,
            "calibrator_hash": surface.calibrator_id,
            "target_period": surface.period,
        }
    )
    return metadata
