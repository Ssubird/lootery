"""Calibrated per-number score surface: the primary output of every source line.

排名是派生量, 不是信息载体。

历史实现在 ``NumberSource`` 边界上只保留 ``ranked_numbers``: 上游打分器本来就算出了
80 个号的连续分数 (``native.sources_from_scores`` 里的 mingpan/data/fusion/residual
四个 score 面), 但转成排名的一瞬间, 分数强弱、分布尖锐程度和不确定性全部丢失。
下游需要概率时只能用 rank 线性反推 (``line_calibration.rank_probability_vector``),
那是一个与模型无关的合成向量 —— 号码层 ECE 长期偏高来自这里, 不是模型退化。

``ScoreSurface`` 保留原始分数, 附带 walk-forward 校准得到的边际概率与逐号不确定性。
``ranked_numbers`` 由分数派生, 并且与旧实现逐位一致 (概率平台内用原始分数破平, 而
isotonic 对原始分数单调, 故排序等价) —— 见 tests/test_score_surface.py。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from co_data_mingpan.constants import (
    KENO8_DRAW_SIZE,
    KENO8_MAX_NUMBER,
    KENO8_MIN_NUMBER,
    KENO8_NUMBERS,
)

NUMBER_COUNT = len(KENO8_NUMBERS)
PROBABILITY_MASS_TOLERANCE = 1e-6
PROJECTION_ITERATIONS = 60
SCORE_PRECISION = 12


@dataclass(frozen=True)
class ScoreSurface:
    """One source line's full evidence for one period.

    ``probabilities`` 是边际概率 P(号码 n 出现在本期开奖), 硬约束 sum == 20:
    快乐8 每期恰开 20 个号, 所以概率质量不是可选的归一化风格, 而是可检验的事实。
    任何来源校准后质量偏离 20 就是校准错了, 必须当场暴露。
    """

    source: str
    period: str
    trained_through: str
    model_hash: str
    calibrator_id: str
    in_sample: bool
    raw_scores: tuple[float, ...]
    probabilities: tuple[float, ...]
    uncertainty: tuple[float, ...]
    mass_before_projection: float

    def __post_init__(self) -> None:
        if not self.model_hash.strip():
            raise ValueError(f"{self.label()}: model_hash is required")
        if not self.calibrator_id.strip():
            raise ValueError(f"{self.label()}: calibrator_id is required")
        if self.model_hash == self.calibrator_id:
            raise ValueError(f"{self.label()}: model_hash and calibrator_id must be distinct identities")
        self._require_widths()
        self._require_probability_mass()
        self._require_probability_bounds()
        self._require_non_negative_uncertainty()

    @property
    def ranked_numbers(self) -> tuple[int, ...]:
        """概率降序; 概率平台内用原始分数破平, 再用号码破平。"""
        return tuple(sorted(KENO8_NUMBERS, key=self._ordering_key))

    def top(self, size: int) -> tuple[int, ...]:
        return self.ranked_numbers[:size]

    def probability_of(self, number: int) -> float:
        return self.probabilities[self._index(number)]

    def uncertainty_of(self, number: int) -> float:
        return self.uncertainty[self._index(number)]

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "period": self.period,
            "trained_through": self.trained_through,
            "model_hash": self.model_hash,
            "calibrator_id": self.calibrator_id,
            "in_sample": self.in_sample,
            "mass_before_projection": round(self.mass_before_projection, 9),
            "raw_scores": [round(value, 9) for value in self.raw_scores],
            "probabilities": [round(value, 9) for value in self.probabilities],
            "uncertainty": [round(value, 9) for value in self.uncertainty],
        }

    def _ordering_key(self, number: int) -> tuple[float, float, int]:
        index = number - KENO8_MIN_NUMBER
        return (
            -round(self.probabilities[index], SCORE_PRECISION),
            -round(self.raw_scores[index], SCORE_PRECISION),
            number,
        )

    def _index(self, number: int) -> int:
        if not KENO8_MIN_NUMBER <= number <= KENO8_MAX_NUMBER:
            raise ValueError(f"{self.label()}: number {number} out of range")
        return number - KENO8_MIN_NUMBER

    def label(self) -> str:
        return f"{self.source}@{self.period}"

    def _require_widths(self) -> None:
        widths = {len(self.raw_scores), len(self.probabilities), len(self.uncertainty)}
        if widths != {NUMBER_COUNT}:
            raise ValueError(f"{self.label()}: every vector must cover {NUMBER_COUNT} numbers, got widths {sorted(widths)}")

    def _require_probability_mass(self) -> None:
        mass = sum(self.probabilities)
        if abs(mass - KENO8_DRAW_SIZE) > PROBABILITY_MASS_TOLERANCE:
            raise ValueError(
                f"{self.label()}: probability mass {mass:.9f} != draw size {KENO8_DRAW_SIZE}; "
                "每期恰开 20 个号, 边际概率之和是硬约束"
            )

    def _require_probability_bounds(self) -> None:
        offenders = [KENO8_NUMBERS[index] for index, value in enumerate(self.probabilities) if not 0.0 <= value <= 1.0]
        if offenders:
            raise ValueError(f"{self.label()}: probabilities outside [0,1] for numbers {offenders}")

    def _require_non_negative_uncertainty(self) -> None:
        offenders = [KENO8_NUMBERS[index] for index, value in enumerate(self.uncertainty) if value < 0.0]
        if offenders:
            raise ValueError(f"{self.label()}: negative uncertainty for numbers {offenders}")


def score_vector(scores: Mapping[int, float]) -> tuple[float, ...]:
    """Score dict → 定长 80 向量。缺号视为缺陷, 直接报错而不是补零。"""
    missing = [number for number in KENO8_NUMBERS if number not in scores]
    if missing:
        raise ValueError(f"score map is missing numbers: {missing[:10]}{'...' if len(missing) > 10 else ''}")
    return tuple(float(scores[number]) for number in KENO8_NUMBERS)


def ranked_from_raw(scores: Sequence[float]) -> tuple[int, ...]:
    """未校准分数的排名, 与 ``native.ranked_numbers`` 逐位一致 (同分按号码升序)。"""
    if len(scores) != NUMBER_COUNT:
        raise ValueError(f"expected {NUMBER_COUNT} scores, got {len(scores)}")
    return tuple(
        sorted(KENO8_NUMBERS, key=lambda number: (-round(float(scores[number - KENO8_MIN_NUMBER]), SCORE_PRECISION), number))
    )


def normalized_share(scores: Sequence[float]) -> tuple[float, ...]:
    """原始分数 → 每期内的 20 个名额份额, 尺度无关。

    命盘分随历史长度累加而增长, 数据线随窗口变化, 两者跨期不可比;
    校准器必须吃一个跨期同分布的输入, 否则 isotonic 学到的是时间趋势而不是分数含义。
    """
    total = float(sum(scores))
    if total <= 0.0:
        raise ValueError("cannot normalize an all-zero score vector; upstream line should not have been emitted")
    return tuple(float(value) * KENO8_DRAW_SIZE / total for value in scores)


def project_to_draw_mass(values: Sequence[float]) -> tuple[float, ...]:
    """Euclidean projection onto {p : Σp == 20, 0 ≤ p ≤ 1}.

    校准器给形状, 物理约束定水平: 每期恰开 20 个号, 所以边际概率之和必须是 20。
    按比例缩放会把高分号推过 1.0 (数学上不可能的概率); 投影是"整体平移后截断",
    以最小改动量满足约束, 且**保序** —— 平移与截断都单调, 只可能并列不可能倒序,
    所以排名等价性不受影响。
    """
    if len(values) != NUMBER_COUNT:
        raise ValueError(f"expected {NUMBER_COUNT} values, got {len(values)}")
    low, high = -1.0, 1.0
    for _ in range(PROJECTION_ITERATIONS):
        middle = (low + high) / 2.0
        if sum(_shifted(values, middle)) < KENO8_DRAW_SIZE:
            low = middle
        else:
            high = middle
    projected = _shifted(values, (low + high) / 2.0)
    mass = sum(projected)
    if abs(mass - KENO8_DRAW_SIZE) > PROBABILITY_MASS_TOLERANCE:
        raise ValueError(f"projection failed to reach draw mass {KENO8_DRAW_SIZE}: got {mass:.9f}")
    return projected


def _shifted(values: Sequence[float], shift: float) -> tuple[float, ...]:
    return tuple(min(1.0, max(0.0, float(value) + shift)) for value in values)
