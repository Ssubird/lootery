"""Walk-forward isotonic calibration: raw line scores → marginal probabilities.

每条 source line 独立校准。校准器只看目标期**之前**已开奖的期, 从不回看未来。

Stage37b 已经实测过这条路径 (号码层 ECE 0.1103 → 0.0037, -96.69%), 但它是在
``rank_probability_vector`` 那个合成向量上做的 post-hoc 补救, 且结论只写进报告没有接线。
这里把校准放回它该在的位置 —— 打分器输出的真实分数 —— 于是概率是模型的产物,
不再是从排名反推出来的人造物。

刷新策略: 每 ``REFIT_BLOCK_PERIODS`` 期重拟合一次 (Stage37b 是每期重拟合 ~1800 次)。
块内使用的校准器仍然只由块起点之前的数据拟合, walk-forward 性质不变。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression

from co_data_mingpan.constants import KENO8_NUMBERS
from co_data_mingpan.sources.score_surface import (
    SCORE_PRECISION,
    ScoreSurface,
    normalized_share,
    project_to_draw_mass,
)

REFIT_BLOCK_PERIODS = 100
MIN_CALIBRATION_PERIODS = 200


@dataclass(frozen=True)
class RawLine:
    """One source line's uncalibrated output for one period."""

    source: str
    period: str
    order: int
    scores: tuple[float, ...]
    actual: frozenset[int]
    model_hash: str
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not self.model_hash.strip():
            raise ValueError(f"{self.source}@{self.period}: model_hash is required")

    @property
    def settled(self) -> bool:
        return bool(self.actual)

    def shares(self) -> tuple[float, ...]:
        return normalized_share(self.scores)

    def labels(self) -> tuple[int, ...]:
        if not self.settled:
            raise ValueError(f"{self.source}@{self.period}: unsettled line has no labels")
        return tuple(1 if number in self.actual else 0 for number in KENO8_NUMBERS)


class IsotonicSurfaceCalibrator:
    """Fitted score→probability map plus level-set sample counts for uncertainty."""

    def __init__(self, source: str, trained_through: str, train_periods: int, train: tuple[np.ndarray, np.ndarray]) -> None:
        self.source = source
        self.trained_through = trained_through
        self.train_periods = train_periods
        self._model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self._model.fit(*train)
        fitted = np.round(self._model.predict(train[0]), SCORE_PRECISION)
        self._levels, self._level_counts = np.unique(fitted, return_counts=True)

    @property
    def calibrator_id(self) -> str:
        return f"isotonic:{self.source}:through_{self.trained_through}:n{self.train_periods}"

    def transform(self, line: RawLine, *, in_sample: bool) -> ScoreSurface:
        fitted = self._model.predict(np.asarray(line.shares(), dtype=np.float64))
        return ScoreSurface(
            source=line.source,
            period=line.period,
            trained_through=self.trained_through,
            model_hash=line.model_hash,
            calibrator_id=self.calibrator_id,
            in_sample=in_sample,
            raw_scores=line.scores,
            probabilities=project_to_draw_mass(fitted.tolist()),
            uncertainty=self._standard_errors(fitted),
            mass_before_projection=float(fitted.sum()),
        )

    def _standard_errors(self, fitted: np.ndarray) -> tuple[float, ...]:
        """Binomial SE of the isotonic level set each number landed on."""
        counts = self._level_counts[self._nearest_level_index(np.round(fitted, SCORE_PRECISION))]
        return tuple(math.sqrt(max(p * (1.0 - p), 0.0) / n) for p, n in zip(fitted.tolist(), counts.tolist()))

    def _nearest_level_index(self, values: np.ndarray) -> np.ndarray:
        if self._levels.size == 1:
            return np.zeros(values.shape, dtype=np.int64)
        upper = np.clip(np.searchsorted(self._levels, values), 1, self._levels.size - 1)
        left_is_closer = values - self._levels[upper - 1] <= self._levels[upper] - values
        return np.where(left_is_closer, upper - 1, upper)


def ordered_settled(lines: Sequence[RawLine]) -> tuple[RawLine, ...]:
    settled = tuple(sorted((line for line in lines if line.settled), key=lambda line: int(line.period)))
    periods = tuple(line.period for line in settled)
    if len(set(periods)) != len(periods):
        raise ValueError("calibration history contains duplicate periods")
    return settled


def fit_calibrator(source: str, train_lines: Sequence[RawLine]) -> IsotonicSurfaceCalibrator:
    if not train_lines:
        raise ValueError(f"{source}: cannot fit a calibrator on zero periods")
    shares = np.concatenate([np.asarray(line.shares(), dtype=np.float64) for line in train_lines])
    labels = np.concatenate([np.asarray(line.labels(), dtype=np.float64) for line in train_lines])
    return IsotonicSurfaceCalibrator(
        source=source,
        trained_through=train_lines[-1].period,
        train_periods=len(train_lines),
        train=(shares, labels),
    )


def calibrate_history(source: str, lines: Sequence[RawLine]) -> tuple[ScoreSurface, ...]:
    """Block-wise walk-forward surfaces for one source's settled history.

    历史不足 ``MIN_CALIBRATION_PERIODS`` 期时返回空元组: 这条线**没有**可信概率,
    调用方必须看得见这个事实 (surface is None), 而不是拿一个假概率继续跑。
    """
    settled = ordered_settled(lines)
    if len(settled) < MIN_CALIBRATION_PERIODS:
        return ()
    calibrator = fit_calibrator(source, settled[:MIN_CALIBRATION_PERIODS])
    surfaces: list[ScoreSurface] = []
    for index, line in enumerate(settled):
        if index > MIN_CALIBRATION_PERIODS and (index - MIN_CALIBRATION_PERIODS) % REFIT_BLOCK_PERIODS == 0:
            calibrator = fit_calibrator(source, settled[:index])
        surfaces.append(calibrator.transform(line, in_sample=index < MIN_CALIBRATION_PERIODS))
    return tuple(surfaces)


def calibrate_target(source: str, history: Sequence[RawLine], target: RawLine) -> ScoreSurface | None:
    """Surface for the not-yet-drawn period, fitted on every settled prior period."""
    settled = ordered_settled(history)
    if len(settled) < MIN_CALIBRATION_PERIODS:
        return None
    return fit_calibrator(source, settled).transform(target, in_sample=False)
