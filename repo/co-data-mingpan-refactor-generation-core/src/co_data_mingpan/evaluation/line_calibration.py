"""Per-line train/holdout ECE from historical sources.

号码层 ECE 计算流程：
1. 取每期 80 号的概率向量。**优先用 ``source.surface.probabilities``** —— 打分器
   经 walk-forward isotonic 校准后的真实边际概率。线没有 surface (历史太短, 或来自
   只输出排名的外部来源) 时才退回 ``rank_probability_vector``：那是从排名线性反推的
   合成向量, 与模型无关, 本身就带固有偏差 (Stage37 记录的 holdout_ece≈0.11 来自这里)。
   两种口径不可混算, 混批直接报错。
2. **Isotonic post-hoc 校准**：在 train 上拟合 prob → empirical_prob 的保序映射,
   transform train/holdout 后再算 ECE。走 surface 口径时这一步近似恒等, 真正有意义的
   数字是 ``raw_holdout_ece`` (上游校准器的样本外表现)。
3. 校准只改概率数字、不改 ranking，因此不影响 pick5 / pool12 / 下游决策。
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression

from co_data_mingpan.constants import KENO8_DRAW_SIZE, KENO8_NUMBERS
from co_data_mingpan.evaluation.calibration import expected_calibration_error
from co_data_mingpan.evaluation.probability_shrinkage import evaluate_shrinkage
from co_data_mingpan.sources.models import NumberSource

NUMBER_COUNT = len(KENO8_NUMBERS)
DEFAULT_HOLDOUT_PERIODS = 60
DEFAULT_ECE_BINS = 10
RANKING_TOP_K = 5
RANDOM_TOP5_EXPECTED_HITS = 1.25
SURFACE_PROBABILITY = "score_surface"
RANK_PROBABILITY = "rank_vector"


@dataclass(frozen=True)
class LineCalibration:
    train_ece: float
    holdout_ece: float
    train_periods: int
    holdout_periods: int
    raw_train_ece: float | None = None
    raw_holdout_ece: float | None = None
    calibrator: str = "isotonic"
    brier_skill_score: float | None = None
    producer_id: str | None = None
    model_hash: str | None = None
    calibrator_hash: str | None = None
    topk_paired_lift: float | None = None
    recent_block_lifts: tuple[float, float] | None = None
    target_period: str | None = None
    trained_through: str | None = None
    input_hash: str | None = None
    selection_independent: bool | None = None
    probability_source: str | None = None
    upstream_calibrator_id: str | None = None
    # Brier skill of the surface as served (after shrinking toward the
    # maximum-entropy null) and of the raw surface, kept side by side so a
    # shrink repair can never hide a surface that had real skill.
    brier_skill_score_unshrunk: float | None = None
    shrinkage: float | None = None

    def as_dict(self) -> dict[str, float | int | str | None]:
        return {
            "train_ece": round(self.train_ece, 6),
            "holdout_ece": round(self.holdout_ece, 6),
            "train_periods": self.train_periods,
            "holdout_periods": self.holdout_periods,
            "raw_train_ece": round(self.raw_train_ece, 6) if self.raw_train_ece is not None else None,
            "raw_holdout_ece": round(self.raw_holdout_ece, 6) if self.raw_holdout_ece is not None else None,
            "calibrator": self.calibrator,
            "brier_skill_score": round(self.brier_skill_score, 6) if self.brier_skill_score is not None else None,
            "producer_id": self.producer_id,
            "model_hash": self.model_hash,
            "calibrator_hash": self.calibrator_hash,
            "topk_paired_lift": round(self.topk_paired_lift, 6) if self.topk_paired_lift is not None else None,
            "recent_block_lifts": list(self.recent_block_lifts) if self.recent_block_lifts is not None else None,
            "target_period": self.target_period,
            "trained_through": self.trained_through,
            "input_hash": self.input_hash,
            "selection_independent": self.selection_independent,
            "probability_source": self.probability_source,
            "upstream_calibrator_id": self.upstream_calibrator_id,
            "brier_skill_score_unshrunk": (
                round(self.brier_skill_score_unshrunk, 6) if self.brier_skill_score_unshrunk is not None else None
            ),
            "shrinkage": round(self.shrinkage, 6) if self.shrinkage is not None else None,
        }


def rank_probability_vector(ranked: Sequence[int], draw_size: int = KENO8_DRAW_SIZE) -> list[float]:
    """Map a ranking to per-number probabilities so that sum(probs) == draw_size.

    Higher rank (smaller index) gets larger probability. Numbers absent from
    ``ranked`` stay at 0; all 80 numbers are normally present in our pipeline.
    """

    if draw_size <= 0:
        raise ValueError("draw_size must be positive")
    total_rank_mass = NUMBER_COUNT * (NUMBER_COUNT + 1) / 2.0
    probs = [0.0] * NUMBER_COUNT
    for index, number in enumerate(ranked[:NUMBER_COUNT]):
        value = int(number)
        if 1 <= value <= NUMBER_COUNT:
            rank_score = float(NUMBER_COUNT - index)
            probs[value - 1] = rank_score * float(draw_size) / total_rank_mass
    return probs


def label_vector(actual: frozenset[int]) -> list[int]:
    return [1 if number in actual else 0 for number in KENO8_NUMBERS]


def split_train_holdout(
    sources: Sequence[NumberSource],
    holdout_size: int,
) -> tuple[tuple[NumberSource, ...], tuple[NumberSource, ...]]:
    if holdout_size <= 0:
        raise ValueError("holdout_size must be positive")
    eligible = tuple(
        source
        for source in sources
        if source.actual_numbers and (source.surface is None or not source.surface.in_sample)
    )
    if len(eligible) < 2:
        return (), ()
    ordered = tuple(sorted(eligible, key=lambda source: int(source.period)))
    cut = max(1, len(ordered) - int(holdout_size))
    if cut >= len(ordered):
        return (), ()
    return ordered[:cut], ordered[cut:]


def probability_source_kind(sources: Sequence[NumberSource]) -> str:
    """整批线的概率口径。混批直接报错: 真实校准概率与 rank 合成向量含义不同, 混算 ECE 无意义。"""
    kinds = {SURFACE_PROBABILITY if source.surface is not None else RANK_PROBABILITY for source in sources}
    if len(kinds) > 1:
        offenders = sorted({source.period for source in sources if source.surface is None})
        raise ValueError(f"mixed probability sources in one line; periods without a surface: {offenders[:10]}")
    return kinds.pop()


def _matrices(
    sources: Sequence[NumberSource],
    *,
    draw_size: int,
    kind: str,
) -> tuple[list[list[float]], list[list[int]]]:
    if kind == SURFACE_PROBABILITY:
        probs = [list(source.surface.probabilities) for source in sources if source.surface is not None]
    else:
        probs = [rank_probability_vector(source.ranked_numbers, draw_size) for source in sources]
    labels = [label_vector(source.actual_numbers) for source in sources]
    return probs, labels


def _flatten(matrix: Sequence[Sequence[float]]) -> np.ndarray:
    return np.array([value for row in matrix for value in row], dtype=np.float64)


def _reshape(flat: np.ndarray, period_count: int) -> list[list[float]]:
    rows = flat.reshape(period_count, NUMBER_COUNT)
    return [list(map(float, row)) for row in rows]


def _ranking_lift(sources: Sequence[NumberSource]) -> float:
    hits = [len(set(source.top(RANKING_TOP_K)) & source.actual_numbers) for source in sources]
    return float(np.mean(hits)) - RANDOM_TOP5_EXPECTED_HITS


def _recent_block_lifts(sources: Sequence[NumberSource]) -> tuple[float, float]:
    split = max(1, len(sources) // 2)
    blocks = (sources[:split], sources[split:])
    lifts = [round(_ranking_lift(block), 6) if block else 0.0 for block in blocks]
    return lifts[0], lifts[1]


def _source_hash(sources: Sequence[NumberSource], kind: str) -> str:
    payload = []
    for source in sources:
        probabilities = list(source.surface.probabilities) if source.surface is not None else None
        payload.append([
            source.period,
            list(source.ranked_numbers),
            probabilities,
            sorted(source.actual_numbers),
        ])
    canonical = json.dumps([kind, payload], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _fit_isotonic(train_probs: Sequence[Sequence[float]], train_labels: Sequence[Sequence[int]]) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(_flatten(train_probs), _flatten(train_labels))
    return iso


def _apply(iso: IsotonicRegression, matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    flat = _flatten(matrix)
    calibrated = iso.predict(flat)
    return _reshape(calibrated, len(matrix))


def consistent_metadata(
    sources: Sequence[NumberSource],
) -> dict[str, object]:
    metadata_rows = tuple(dict(source.metadata or {}) for source in sources)
    fields = (
        "producer_id",
        "producer",
        "model_hash",
        "config_hash",
        "calibrator_hash",
        "target_period",
        "selection_independent",
    )
    for field in fields:
        values = {
            json.dumps(
                row[field],
                ensure_ascii=True,
                sort_keys=True,
                default=str,
            )
            for row in metadata_rows
            if field in row
        }
        if len(values) > 1 and field not in {
            "target_period",
            "calibrator_hash",
            "model_hash",
        }:
            raise ValueError(
                f"source metadata differs across evidence periods: {field}"
            )
    return metadata_rows[-1]


def evidence_identity(
    sources: Sequence[NumberSource],
    *fields: str,
) -> str | None:
    values = sorted(
        {
            str(value)
            for source in sources
            for field in fields
            if (value := dict(source.metadata or {}).get(field)) is not None
        }
    )
    if not values:
        return None
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def calibrate_line(
    sources: Sequence[NumberSource],
    *,
    holdout_size: int = DEFAULT_HOLDOUT_PERIODS,
    bins: int = DEFAULT_ECE_BINS,
    draw_size: int = KENO8_DRAW_SIZE,
    target_period: str | None = None,
) -> LineCalibration | None:
    train, holdout = split_train_holdout(sources, holdout_size)
    if not train or not holdout:
        return None
    kind = probability_source_kind((*train, *holdout))
    train_probs, train_labels = _matrices(train, draw_size=draw_size, kind=kind)
    holdout_probs, holdout_labels = _matrices(holdout, draw_size=draw_size, kind=kind)
    raw_train_ece = expected_calibration_error(train_probs, train_labels, bins)
    raw_holdout_ece = expected_calibration_error(holdout_probs, holdout_labels, bins)
    iso = _fit_isotonic(train_probs, train_labels)
    cal_train = _apply(iso, train_probs)
    cal_holdout = _apply(iso, holdout_probs)
    metadata = consistent_metadata((*train, *holdout))
    producer_id = metadata.get("producer_id") or metadata.get("producer")
    model_hash = evidence_identity((*train, *holdout), "model_hash", "config_hash")
    calibrator_hash = metadata.get("calibrator_hash")
    surface_backed = kind == SURFACE_PROBABILITY
    train_ece = raw_train_ece if surface_backed else expected_calibration_error(cal_train, train_labels, bins)
    holdout_ece = raw_holdout_ece if surface_backed else expected_calibration_error(cal_holdout, holdout_labels, bins)
    brier_probs = holdout_probs if surface_backed else cal_holdout
    brier_train = train_probs if surface_backed else cal_train
    # Shrink toward the maximum-entropy null, with lambda fit on train only.
    # Without this the served surface scored a *negative* Brier skill (worse
    # than the constant 0.25 predictor) on all three production lines.
    shrink = evaluate_shrinkage(brier_train, train_labels, brier_probs, holdout_labels)
    return LineCalibration(
        train_ece=train_ece,
        holdout_ece=holdout_ece,
        train_periods=len(train),
        holdout_periods=len(holdout),
        raw_train_ece=raw_train_ece,
        raw_holdout_ece=raw_holdout_ece,
        calibrator="isotonic",
        brier_skill_score=shrink["holdout_bss_shrunk"],
        brier_skill_score_unshrunk=shrink["holdout_bss_unshrunk"],
        shrinkage=shrink["lambda"],
        producer_id=str(producer_id) if producer_id is not None else None,
        model_hash=str(model_hash) if model_hash is not None else None,
        calibrator_hash=str(calibrator_hash) if calibrator_hash is not None else None,
        topk_paired_lift=_ranking_lift(holdout),
        recent_block_lifts=_recent_block_lifts(holdout),
        target_period=target_period,
        trained_through=str(train[-1].period),
        input_hash=_source_hash((*train, *holdout), kind),
        selection_independent=bool(metadata["selection_independent"]) if "selection_independent" in metadata else None,
        probability_source=kind,
        upstream_calibrator_id=holdout[-1].surface.calibrator_id if holdout[-1].surface is not None else None,
    )
