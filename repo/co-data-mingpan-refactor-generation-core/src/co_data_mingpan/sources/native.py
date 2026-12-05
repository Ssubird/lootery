"""Native Keno8 number sources built inside this repo.

打分器层: 输出每个号的连续分数。分数如何变成概率交给
``sources.surface_calibration``, 如何变成 ``NumberSource`` 交给 ``sources.native_bundle``。
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections import defaultdict, deque
from functools import lru_cache
from typing import Any, Mapping, Sequence

from co_data_mingpan.config import AppConfig
from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.data.repositories import PredictDataRepository
from co_data_mingpan.number_utils import unique_numbers
from co_data_mingpan.sources.fusion import rank_fusion_v0
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.native_bundle import NativeBundle, calibrated_bundle
from co_data_mingpan.sources.score_surface import score_vector
from co_data_mingpan.sources.surface_calibration import RawLine


MINGPAN_DAILY_MUTAGEN_WEIGHT = 2.0
MINGPAN_HOURLY_MUTAGEN_WEIGHT = 1.4
MINGPAN_DAILY_STEM_WEIGHT = 1.0
MINGPAN_DAILY_BRANCH_WEIGHT = 0.7
MINGPAN_HOURLY_STEM_WEIGHT = 0.6
MINGPAN_HOURLY_BRANCH_WEIGHT = 0.4
RECENT_BASE_WEIGHT = 0.25
RECENT_WINDOW = 24
CODEX_DEFAULT_WEIGHT = 1.0
RANK_BASE = 22.0
# 校准后的 ScoreSurface 融合权重。
FUSION_MINGPAN_WEIGHT = 0.45
FUSION_DATA_WEIGHT = 0.55
NATIVE_DATA_MOMENTUM_WINDOW = 24
NATIVE_DATA_MOMENTUM_WEIGHT = 0.5
NATIVE_DATA_FREQUENCY_WINDOW = 120
NATIVE_DATA_FREQUENCY_WEIGHT = 1.0
RESIDUAL_BASE_WEIGHT = 0.35
RESIDUAL_OFFSET_ONE_WEIGHT = 1.1
RESIDUAL_OFFSET_TWO_WEIGHT = 0.45
RESIDUAL_TOP_SIZE = 12
OFFSET_ONE = 1
OFFSET_TWO = 2
SCORE_PRECISION = 12
NATIVE_PRODUCER_ID = "native_generation_core"
NATIVE_MODEL_FUNCTIONS = (
    "mingpan_scores_for_target",
    "mingpan_row_weight",
    "native_data_scores",
    "data_scores_from_sources",
)

CODEX_WEIGHTS = {
    "codex_target20": 1.25,
    "codex_pool_quant": 1.1,
    "codex_pool_super": 1.05,
    "codex_pool_cold": 0.85,
    "codex_single_cover": 0.75,
    "codex_single_end2end": 0.75,
}

SCALAR_ENERGY_WEIGHTS = {
    "daily_stem": MINGPAN_DAILY_STEM_WEIGHT,
    "daily_branch": MINGPAN_DAILY_BRANCH_WEIGHT,
    "hourly_stem": MINGPAN_HOURLY_STEM_WEIGHT,
    "hourly_branch": MINGPAN_HOURLY_BRANCH_WEIGHT,
}
MUTAGEN_ENERGY_WEIGHTS = {
    "daily_mutagen": MINGPAN_DAILY_MUTAGEN_WEIGHT,
    "hourly_mutagen": MINGPAN_HOURLY_MUTAGEN_WEIGHT,
}


class MingpanHistoryIndex:
    """Incremental sufficient statistics for the historical mingpan score."""

    def __init__(self) -> None:
        self._scalar: dict[str, dict[Any, list[int]]] = {
            key: {} for key in SCALAR_ENERGY_WEIGHTS
        }
        self._mutagen: dict[str, dict[Any, list[int]]] = {
            key: {} for key in MUTAGEN_ENERGY_WEIGHTS
        }
        self._recent: deque[tuple[int, ...]] = deque(maxlen=RECENT_WINDOW)

    def scores_for(self, target: Mapping[str, Any]) -> dict[int, float]:
        signature = energy_signature(target)
        scores = base_scores()
        self._add_signature_scores(scores, signature)
        self._add_recency_scores(scores)
        return scores

    def add(self, row: Mapping[str, Any]) -> None:
        signature = energy_signature(row)
        numbers = row_numbers(row)
        for key in SCALAR_ENERGY_WEIGHTS:
            value = signature[key]
            if value:
                increment_counts(self._scalar[key], value, numbers)
        for key in MUTAGEN_ENERGY_WEIGHTS:
            for value in set(signature[key]):
                increment_counts(self._mutagen[key], value, numbers)
        self._recent.append(numbers)

    def _add_signature_scores(self, scores: dict[int, float], signature: Mapping[str, Any]) -> None:
        for key, weight in SCALAR_ENERGY_WEIGHTS.items():
            value = signature[key]
            if value:
                add_count_scores(scores, self._scalar[key].get(value), weight)
        for key, weight in MUTAGEN_ENERGY_WEIGHTS.items():
            for value in set(signature[key]):
                add_count_scores(scores, self._mutagen[key].get(value), weight)

    def _add_recency_scores(self, scores: dict[int, float]) -> None:
        recent = tuple(self._recent)
        for index, numbers in enumerate(recent):
            add_recent_scores(scores, numbers, index, len(recent))


def build_native_sources(
    config: AppConfig,
    current_codex: Sequence[NumberSource],
    historical_codex: Sequence[NumberSource],
) -> NativeBundle:
    rows = PredictDataRepository(config.paths.predict_data).rows()
    if not rows:
        raise ValueError(f"empty predict data: {config.paths.predict_data}")
    return calibrated_bundle(
        historical=build_historical(rows, historical_codex),
        current=build_current(rows, current_codex),
    )


def build_current(rows: Sequence[Mapping[str, Any]], codex_sources: Sequence[NumberSource]) -> tuple[RawLine, ...]:
    target = rows[-1]
    history = [row for row in rows[:-1] if row_numbers(row)]
    target_period = str(target["period"])
    mingpan_scores = mingpan_scores_for_target(target, history)
    data_scores = data_scores_from_sources(codex_sources)
    if not data_scores:
        data_scores = native_data_scores(history)
    metadata = {
        "mingpan_line": source_metadata(
            "mingpan_line",
            codex_sources=(),
        ),
        "data_line": source_metadata(
            "data_line",
            codex_sources=codex_sources,
        ),
    }
    return raw_lines_from_scores(
        target_period,
        mingpan_scores,
        data_scores,
        actual=frozenset(),
        order=0,
        metadata=metadata,
    )


def build_historical(
    rows: Sequence[Mapping[str, Any]],
    codex_sources: Sequence[NumberSource],
) -> tuple[RawLine, ...]:
    codex_by_period = group_sources(codex_sources)
    history: list[Mapping[str, Any]] = []
    mingpan_index = MingpanHistoryIndex()
    lines: list[RawLine] = []
    for row in rows:
        actual = frozenset(row_numbers(row))
        if not actual:
            continue
        period = str(row["period"])
        mingpan_scores = mingpan_index.scores_for(row)
        period_sources = codex_by_period.get(period, ())
        data_scores = data_scores_from_sources(period_sources)
        if not data_scores:
            data_scores = native_data_scores(history)
        metadata = {
            "mingpan_line": source_metadata(
                "mingpan_line",
                codex_sources=(),
            ),
            "data_line": source_metadata(
                "data_line",
                codex_sources=period_sources,
            ),
        }
        lines.extend(
            raw_lines_from_scores(
                period,
                mingpan_scores,
                data_scores,
                actual,
                order=len(lines),
                metadata=metadata,
            )
        )
        history.append(row)
        mingpan_index.add(row)
    return tuple(lines)


@lru_cache(maxsize=1)
def native_model_hash() -> str:
    payload = {
        "constants": {
            "codex_weights": CODEX_WEIGHTS,
            "fusion_weights": [
                FUSION_MINGPAN_WEIGHT,
                FUSION_DATA_WEIGHT,
            ],
            "frequency_window": NATIVE_DATA_FREQUENCY_WINDOW,
            "momentum_window": NATIVE_DATA_MOMENTUM_WINDOW,
        },
        "functions": {
            name: inspect.getsource(globals()[name])
            for name in NATIVE_MODEL_FUNCTIONS
        },
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def canonical_upstream_source(source: NumberSource) -> str:
    metadata = dict(source.metadata or {})
    identity = {
        "name": source.name,
        "producer_id": metadata.get("producer_id"),
        "model_hash": metadata.get("model_hash"),
        "config_hash": metadata.get("config_hash"),
    }
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def source_metadata(
    source: str,
    *,
    codex_sources: Sequence[NumberSource],
) -> dict[str, object]:
    upstream = tuple(
        sorted(
            canonical_upstream_source(item)
            for item in codex_sources
        )
    )
    return {
        "producer_id": f"{NATIVE_PRODUCER_ID}:{source}",
        "model_hash": source_model_hash(source, upstream),
        "selection_independent": True,
        "upstream_sources": upstream,
    }


def source_model_hash(source: str, upstream: Sequence[str]) -> str:
    payload = {
        "native_generation_core": native_model_hash(),
        "source": source,
        "upstream_sources": tuple(upstream),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def raw_lines_from_scores(
    period: str,
    mingpan_scores: Mapping[int, float],
    data_scores: Mapping[int, float],
    actual: frozenset[int],
    *,
    order: int,
    metadata: Mapping[str, Mapping[str, object]],
) -> tuple[RawLine, ...]:
    """打分器输出 → 未校准的原始分数线。

    分数在这里**不**被压成排名: 强弱、尖锐程度都要留给校准层。
    data_scores 为空 (早期历史不足以构造数据线) 时只出命盘线, 不编造数据线。
    """
    named = [("mingpan_line", mingpan_scores)]
    if data_scores:
        named.append(("data_line", data_scores))
    return tuple(
        RawLine(
            source=name,
            period=period,
            order=order + index,
            scores=score_vector(scores),
            actual=actual,
            model_hash=str(metadata[name]["model_hash"]),
            metadata=metadata[name],
        )
        for index, (name, scores) in enumerate(named)
        if any(scores.values())
    )


def mingpan_scores_for_target(target: Mapping[str, Any], history: Sequence[Mapping[str, Any]]) -> dict[int, float]:
    scores = base_scores()
    target_energy = energy_signature(target)
    for index, row in enumerate(history):
        weight = mingpan_row_weight(target_energy, energy_signature(row))
        add_number_scores(scores, row_numbers(row), weight)
        add_recent_scores(scores, row_numbers(row), index, len(history))
    return scores


def mingpan_row_weight(target: Mapping[str, Any], row: Mapping[str, Any]) -> float:
    return (
        MINGPAN_DAILY_MUTAGEN_WEIGHT * overlap(target["daily_mutagen"], row["daily_mutagen"])
        + MINGPAN_HOURLY_MUTAGEN_WEIGHT * overlap(target["hourly_mutagen"], row["hourly_mutagen"])
        + equal_weight(target["daily_stem"], row["daily_stem"], MINGPAN_DAILY_STEM_WEIGHT)
        + equal_weight(target["daily_branch"], row["daily_branch"], MINGPAN_DAILY_BRANCH_WEIGHT)
        + equal_weight(target["hourly_stem"], row["hourly_stem"], MINGPAN_HOURLY_STEM_WEIGHT)
        + equal_weight(target["hourly_branch"], row["hourly_branch"], MINGPAN_HOURLY_BRANCH_WEIGHT)
    )


def data_scores_from_sources(sources: Sequence[NumberSource]) -> dict[int, float]:
    if not sources:
        return {}
    scores = base_scores()
    for source_item in sources:
        add_ranked_source(scores, source_item.ranked_numbers, CODEX_WEIGHTS.get(source_item.name, CODEX_DEFAULT_WEIGHT))
    return scores


def native_data_scores(history: Sequence[Mapping[str, Any]]) -> dict[int, float]:
    """Codex-free data line: recency momentum + long-window frequency on actual draws.

    Returns empty dict when history is too thin to form a meaningful ranking,
    so callers can fall back to mingpan-only output for early periods.
    """
    if len(history) < NATIVE_DATA_MOMENTUM_WINDOW:
        return {}
    scores = base_scores()
    relevant = history[-NATIVE_DATA_FREQUENCY_WINDOW:]
    total = len(relevant)
    for index, row in enumerate(relevant):
        numbers = row_numbers(row)
        if not numbers:
            continue
        distance = total - index
        if distance <= NATIVE_DATA_MOMENTUM_WINDOW:
            momentum = (NATIVE_DATA_MOMENTUM_WINDOW - distance + 1) * NATIVE_DATA_MOMENTUM_WEIGHT
            for number in numbers:
                scores[number] += momentum
        if distance <= NATIVE_DATA_FREQUENCY_WINDOW:
            for number in numbers:
                scores[number] += NATIVE_DATA_FREQUENCY_WEIGHT
    return scores


def increment_counts(index: dict[Any, list[int]], value: Any, numbers: Sequence[int]) -> None:
    counts = index.setdefault(value, [0] * (KENO8_MAX_NUMBER + 1))
    for number in numbers:
        counts[number] += 1


def add_count_scores(scores: dict[int, float], counts: Sequence[int] | None, weight: float) -> None:
    if counts is None:
        return
    for number in all_numbers():
        scores[number] += float(counts[number]) * weight


def residual_attention_scores(fusion_scores: Mapping[int, float]) -> dict[int, float]:
    scores = base_scores()
    for number in ranked_numbers(fusion_scores)[:RESIDUAL_TOP_SIZE]:
        scores[number] += fusion_scores[number] * RESIDUAL_BASE_WEIGHT
        add_offset_score(scores, number, OFFSET_ONE, fusion_scores[number] * RESIDUAL_OFFSET_ONE_WEIGHT)
        add_offset_score(scores, number, OFFSET_TWO, fusion_scores[number] * RESIDUAL_OFFSET_TWO_WEIGHT)
    return scores


def combine_scores(
    left: Mapping[int, float],
    right: Mapping[int, float],
    left_weight: float,
    right_weight: float,
) -> dict[int, float]:
    """Legacy rank-fusion baseline retained for historical comparisons only."""
    return rank_fusion_v0(left, right, left_weight, right_weight)


def rank_scores(scores: Mapping[int, float]) -> dict[int, float]:
    """Score → 名次分 (80 个号, top=80 … last=1); 同分并列取平均名次分。

    并列平均是必须的: 零分号占大段, 若按号码顺序排会人为抬高小号。
    """
    by_score: dict[float, list[int]] = defaultdict(list)
    for number in all_numbers():
        by_score[round(float(scores.get(number, 0.0)), SCORE_PRECISION)].append(number)
    ranked: dict[int, float] = {}
    position = float(KENO8_MAX_NUMBER - KENO8_MIN_NUMBER + 1)
    for value in sorted(by_score, reverse=True):
        group = by_score[value]
        average = position - (len(group) - 1) / 2.0
        for number in group:
            ranked[number] = average
        position -= len(group)
    return ranked


def add_ranked_source(scores: dict[int, float], numbers: Sequence[int], weight: float) -> None:
    for rank, number in enumerate(unique_numbers(numbers), start=1):
        scores[number] += weight * max(1.0, RANK_BASE - rank)


def add_number_scores(scores: dict[int, float], numbers: Sequence[int], weight: float) -> None:
    if weight <= 0:
        return
    for number in numbers:
        scores[number] += weight


def add_recent_scores(scores: dict[int, float], numbers: Sequence[int], index: int, total: int) -> None:
    distance = total - index
    if distance > RECENT_WINDOW:
        return
    weight = RECENT_BASE_WEIGHT * (RECENT_WINDOW - distance + 1)
    for number in numbers:
        scores[number] += weight


def add_offset_score(scores: dict[int, float], number: int, offset: int, weight: float) -> None:
    for candidate in (number - offset, number + offset):
        if KENO8_MIN_NUMBER <= candidate <= KENO8_MAX_NUMBER:
            scores[candidate] += weight


def group_sources(sources: Sequence[NumberSource]) -> dict[str, tuple[NumberSource, ...]]:
    grouped: dict[str, list[NumberSource]] = defaultdict(list)
    for source_item in sources:
        grouped[source_item.period].append(source_item)
    return {period: tuple(rows) for period, rows in grouped.items()}


def ranked_numbers(scores: Mapping[int, float]) -> tuple[int, ...]:
    return tuple(
        sorted(
            all_numbers(),
            key=lambda number: (-round(float(scores.get(number, 0.0)), SCORE_PRECISION), number),
        )
    )


def base_scores() -> dict[int, float]:
    return {number: 0.0 for number in all_numbers()}


def all_numbers() -> range:
    return range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1)


def row_numbers(row: Mapping[str, Any]) -> tuple[int, ...]:
    return unique_numbers(row.get("numbers") or ())


def energy_signature(row: Mapping[str, Any]) -> dict[str, Any]:
    daily = energy_block(row, "daily_energy")
    hourly = energy_block(row, "hourly_energy")
    return {
        "daily_stem": daily.get("stem"),
        "daily_branch": daily.get("branch"),
        "daily_mutagen": tuple(daily.get("mutagen") or ()),
        "hourly_stem": hourly.get("stem"),
        "hourly_branch": hourly.get("branch"),
        "hourly_mutagen": tuple(hourly.get("mutagen") or ()),
    }


def energy_block(row: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = row.get(key) or {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping in period {row.get('period')}")
    return value


def overlap(left: Sequence[Any], right: Sequence[Any]) -> int:
    return len(set(left) & set(right))


def equal_weight(left: Any, right: Any, weight: float) -> float:
    return weight if left and left == right else 0.0
