"""Logit-space weighted fusion of calibrated score surfaces.

排名融合只是 baseline, 不是终点。

旧的 rank 融合 (``rank_fusion_v0``, 从 ``native.combine_scores`` 移过来) 先把每条线的
分数压成名次分再加权 —— 名次分对尺度和分布形状免疫, 但融合发生之前, 概率的强弱与
不确定性信息已经丢过一次。``fuse`` 直接在 logit 空间做凸加权: logit 把 [0,1] 的概率
展开成全实数轴, 加权平均不再被边界挤压, 融合后的形状由各线的真实概率决定, 而不是
由"谁的名次分更尖"决定。融合结果重投影回 {Σp == 20} 硬约束, 输出仍是一个可校验的
``ScoreSurface``。

未知来源一律硬报错: 权重表里没有的 surface 不允许静默丢弃, 那是"融合少了一条线却
看起来正常"的标准假阳性来源。
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping, Sequence

from co_data_mingpan.constants import KENO8_DRAW_SIZE, KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.sources.score_surface import (
    NUMBER_COUNT,
    SCORE_PRECISION,
    ScoreSurface,
    project_to_draw_mass,
)

FUSED_SOURCE_NAME = "surface_fusion"
LOGIT_EPSILON = 1e-9
WEIGHT_SUM_TOLERANCE = 1e-9
DIGEST_PREFIX_LENGTH = 12


def fuse(
    surfaces: Sequence[ScoreSurface],
    weights: Mapping[str, float],
    *,
    source: str = FUSED_SOURCE_NAME,
) -> ScoreSurface:
    """Weighted logit-space blend of same-period surfaces into a new ScoreSurface.

    每条 surface 的概率向量先过 ``_logit``, 按 ``weights[source]`` 做加权和,
    sigmoid 折回概率后由 ``project_to_draw_mass`` 落回 Σp == 20 约束。
    要求全部输入同 ``period``; 每条线可以有各自合法的 ``trained_through``，融合产物
    记录其中最新的截止期，而逐线校准器身份完整进入 ``calibrator_id``。权重必须恰好
    覆盖每条输入线、非负且 Σw == 1。
    """
    if not surfaces:
        raise ValueError("fuse requires at least one surface")
    reference = surfaces[0]
    for surface in surfaces:
        if surface.period != reference.period:
            raise ValueError(
                f"cannot fuse mixed periods: {surface.label()} vs {reference.label()}"
            )
    normalized = _normalized_weights(surfaces, weights)
    per_surface_logits = tuple(_logit(surface.probabilities) for surface in surfaces)
    blended = _weighted_sum(per_surface_logits, tuple(normalized[name] for name in _surface_names(surfaces)))
    probabilities = _sigmoid(blended)
    return ScoreSurface(
        source=source,
        period=reference.period,
        trained_through=max(surface.trained_through for surface in surfaces),
        model_hash=_fused_model_hash(surfaces, normalized),
        calibrator_id=_fused_calibrator_id(surfaces, normalized),
        in_sample=all(surface.in_sample for surface in surfaces),
        raw_scores=_weighted_raw_scores(surfaces, normalized),
        probabilities=project_to_draw_mass(probabilities),
        uncertainty=_combined_uncertainty(surfaces, normalized),
        mass_before_projection=sum(probabilities),
    )


def rank_fusion_v0(
    left: Mapping[int, float],
    right: Mapping[int, float],
    left_weight: float,
    right_weight: float,
) -> dict[int, float]:
    """具名 baseline: 名次分加权融合 (原 ``native.combine_scores``)。

    两个 score 面先各自转为同构名次分 (top=80 … last=1, 同分取平均名次) 再加权。
    名次分对尺度与形状免疫, 但也因此丢弃概率强弱 —— 新代码应改用 ``fuse``
    在 logit 空间融合 ``ScoreSurface``; 此函数保留为对照基线, 供回归测试锚定旧行为。
    """
    left_ranked = _rank_scores(left)
    right_ranked = _rank_scores(right)
    return {
        number: left_ranked[number] * left_weight + right_ranked[number] * right_weight
        for number in range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1)
    }


def _surface_names(surfaces: Sequence[ScoreSurface]) -> tuple[str, ...]:
    return tuple(surface.source for surface in surfaces)


def _normalized_weights(
    surfaces: Sequence[ScoreSurface],
    weights: Mapping[str, float],
) -> dict[str, float]:
    names = _surface_names(surfaces)
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate surface sources in one fusion: {sorted(names)}")
    missing = [name for name in names if name not in weights]
    if missing:
        raise KeyError(f"fusion weights are missing sources: {missing}")
    unknown = sorted(set(weights) - set(names))
    if unknown:
        raise KeyError(f"fusion weights reference unknown sources: {unknown}")
    normalized = {name: float(weights[name]) for name in names}
    negatives = [name for name, value in normalized.items() if value < 0.0]
    if negatives:
        raise ValueError(f"negative fusion weights for sources: {negatives}")
    total = sum(normalized.values())
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise ValueError(f"fusion weights must sum to 1.0, got {total:.12f}")
    return normalized


def _logit(probabilities: Sequence[float]) -> tuple[float, ...]:
    if len(probabilities) != NUMBER_COUNT:
        raise ValueError(f"expected {NUMBER_COUNT} probabilities, got {len(probabilities)}")
    return tuple(math.log(_clipped(value) / (1.0 - _clipped(value))) for value in probabilities)


def _clipped(probability: float) -> float:
    return min(1.0 - LOGIT_EPSILON, max(LOGIT_EPSILON, float(probability)))


def _weighted_sum(logits: Sequence[Sequence[float]], weights: Sequence[float]) -> tuple[float, ...]:
    if len(logits) != len(weights):
        raise ValueError(f"logit rows ({len(logits)}) and weights ({len(weights)}) must align")
    for row in logits:
        if len(row) != NUMBER_COUNT:
            raise ValueError(f"expected {NUMBER_COUNT} logits per row, got {len(row)}")
    return tuple(
        math.fsum(weight * row[index] for row, weight in zip(logits, weights))
        for index in range(NUMBER_COUNT)
    )


def _sigmoid(values: Sequence[float]) -> tuple[float, ...]:
    return tuple(1.0 / (1.0 + math.exp(-value)) for value in values)


def _weighted_raw_scores(
    surfaces: Sequence[ScoreSurface],
    weights: Mapping[str, float],
) -> tuple[float, ...]:
    return tuple(
        math.fsum(weights[surface.source] * surface.raw_scores[index] for surface in surfaces)
        for index in range(NUMBER_COUNT)
    )


def _combined_uncertainty(
    surfaces: Sequence[ScoreSurface],
    weights: Mapping[str, float],
) -> tuple[float, ...]:
    """独立线假设下的方差传播: Var(Σ wᵢxᵢ) = Σ wᵢ²σᵢ²。"""
    return tuple(
        math.sqrt(math.fsum((weights[surface.source] * surface.uncertainty[index]) ** 2 for surface in surfaces))
        for index in range(NUMBER_COUNT)
    )


def _fused_calibrator_id(surfaces: Sequence[ScoreSurface], weights: Mapping[str, float]) -> str:
    payload = json.dumps(
        sorted(
            [surface.source, surface.calibrator_id, weights[surface.source]]
            for surface in surfaces
        ),
        ensure_ascii=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:DIGEST_PREFIX_LENGTH]
    return f"logit_fusion:{digest}"


def _fused_model_hash(surfaces: Sequence[ScoreSurface], weights: Mapping[str, float]) -> str:
    payload = {
        "algorithm": "logit_space_weighted_mean_v1",
        "upstream_models": sorted(
            [surface.source, surface.model_hash, weights[surface.source]]
            for surface in surfaces
        ),
    }
    canonical = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _rank_scores(scores: Mapping[int, float]) -> dict[int, float]:
    """Score → 名次分 (80 个号, top=80 … last=1); 同分并列取平均名次分。

    并列平均是必须的: 零分号占大段, 若按号码顺序排会人为抬高小号。
    """
    by_score: dict[float, list[int]] = {}
    for number in range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1):
        by_score.setdefault(round(float(scores.get(number, 0.0)), SCORE_PRECISION), []).append(number)
    ranked: dict[int, float] = {}
    position = float(KENO8_MAX_NUMBER - KENO8_MIN_NUMBER + 1)
    for value in sorted(by_score, reverse=True):
        group = by_score[value]
        average = position - (len(group) - 1) / 2.0
        for number in group:
            ranked[number] = average
        position -= len(group)
    return ranked
