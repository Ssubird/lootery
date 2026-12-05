"""Residual-attention feature matrix and model built from NumberSource rows."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Mapping, Sequence

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from co_data_mingpan.constants import KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.sources.models import NumberSource


TOP_CUTS = (5, 10, 12, 20)
NEAR_RADII = (1, 2)
MIN_TRAIN_PERIODS = 24
RANDOM_STATE = 7
TREE_COUNT = 80
TREE_MAX_DEPTH = 8
TREE_MIN_LEAF = 6
MODEL_N_JOBS = -1
MISSING_RANK = KENO8_MAX_NUMBER + 1
RESIDUAL_SOURCE_NAMES = (
    "mingpan_line",
    "data_line",
    "fusion_line",
    "residual_attention_reference",
    "codex_target20",
    "codex_pool_quant",
    "codex_pool_super",
    "codex_pool_cold",
)


@dataclass(frozen=True)
class ResidualFeatureMatrix:
    features: np.ndarray
    labels: np.ndarray
    periods: tuple[str, ...]
    numbers: tuple[int, ...]
    source_names: tuple[str, ...]


@dataclass(frozen=True)
class ResidualLineBundle:
    current: NumberSource
    historical: tuple[NumberSource, ...]
    matrix: ResidualFeatureMatrix


def build_residual_line_bundle(
    *,
    current_sources: Sequence[NumberSource],
    historical_sources: Sequence[NumberSource],
    validation_window: int,
) -> ResidualLineBundle:
    source_names = available_source_names(current_sources, historical_sources)
    period_rows = complete_period_rows(historical_sources, source_names)
    matrix = build_training_matrix(period_rows, source_names)
    current_rank = rank_current(current_sources, matrix, source_names)
    historical = walk_forward_sources(period_rows, matrix, source_names, validation_window)
    period = current_sources[0].period if current_sources else ""
    return ResidualLineBundle(
        current=NumberSource.create(
            name="residual_attention_line",
            family="residual_attention_ml",
            period=period,
            ranked_numbers=current_rank,
            metadata=matrix_metadata(matrix),
        ),
        historical=tuple(historical),
        matrix=matrix,
    )


def available_source_names(
    current_sources: Sequence[NumberSource],
    historical_sources: Sequence[NumberSource],
) -> tuple[str, ...]:
    current_names = {source.name for source in current_sources}
    historical_names = {source.name for source in historical_sources}
    names = tuple(name for name in RESIDUAL_SOURCE_NAMES if name in current_names and name in historical_names)
    missing = [name for name in RESIDUAL_SOURCE_NAMES[:4] if name not in names]
    if missing:
        raise ValueError(f"missing required residual sources: {missing}")
    return names


def complete_period_rows(
    historical_sources: Sequence[NumberSource],
    source_names: Sequence[str],
) -> list[dict[str, NumberSource]]:
    grouped: dict[str, dict[str, NumberSource]] = {}
    for source in historical_sources:
        if source.name in source_names and source.actual_numbers:
            grouped.setdefault(source.period, {})[source.name] = source
    rows = [grouped[period] for period in sorted(grouped, key=int) if set(source_names) <= set(grouped[period])]
    if len(rows) < MIN_TRAIN_PERIODS + 1:
        raise ValueError(f"need at least {MIN_TRAIN_PERIODS + 1} complete residual periods, got {len(rows)}")
    return rows


def build_training_matrix(
    period_rows: Sequence[Mapping[str, NumberSource]],
    source_names: Sequence[str],
) -> ResidualFeatureMatrix:
    features = []
    labels = []
    periods = []
    numbers = []
    for row in period_rows:
        actual = actual_numbers(row)
        period = next(iter(row.values())).period
        for number in all_numbers():
            features.append(feature_row(row, source_names, number))
            labels.append(int(number in actual))
            periods.append(period)
            numbers.append(number)
    label_array = np.asarray(labels, dtype=np.int8)
    validate_labels(label_array)
    return ResidualFeatureMatrix(
        features=np.asarray(features, dtype=np.float32),
        labels=label_array,
        periods=tuple(periods),
        numbers=tuple(numbers),
        source_names=tuple(source_names),
    )


def rank_current(
    current_sources: Sequence[NumberSource],
    matrix: ResidualFeatureMatrix,
    source_names: Sequence[str],
) -> tuple[int, ...]:
    current_row = row_from_sources(current_sources, source_names)
    model = fit_model(matrix)
    return rank_numbers(model, current_row, source_names)


def walk_forward_sources(
    period_rows: Sequence[Mapping[str, NumberSource]],
    matrix: ResidualFeatureMatrix,
    source_names: Sequence[str],
    validation_window: int,
) -> list[NumberSource]:
    start = max(MIN_TRAIN_PERIODS, len(period_rows) - validation_window)
    rows = []
    for index in range(start, len(period_rows)):
        model = fit_model(matrix_prefix(matrix, index))
        ranked = rank_numbers(model, period_rows[index], source_names)
        sample = next(iter(period_rows[index].values()))
        rows.append(NumberSource.create(
            name="residual_attention_line",
            family="residual_attention_ml",
            period=sample.period,
            ranked_numbers=ranked,
            actual_numbers=sample.actual_numbers,
        ))
    return rows


def matrix_prefix(matrix: ResidualFeatureMatrix, period_count: int) -> ResidualFeatureMatrix:
    row_count = period_count * len(tuple(all_numbers()))
    return ResidualFeatureMatrix(
        features=matrix.features[:row_count],
        labels=matrix.labels[:row_count],
        periods=matrix.periods[:row_count],
        numbers=matrix.numbers[:row_count],
        source_names=matrix.source_names,
    )


def fit_model(matrix: ResidualFeatureMatrix) -> ExtraTreesClassifier:
    model = ExtraTreesClassifier(
        n_estimators=TREE_COUNT,
        max_depth=TREE_MAX_DEPTH,
        min_samples_leaf=TREE_MIN_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=MODEL_N_JOBS,
    )
    model.fit(matrix.features, matrix.labels)
    return model


def rank_numbers(
    model: ExtraTreesClassifier,
    row: Mapping[str, NumberSource],
    source_names: Sequence[str],
) -> tuple[int, ...]:
    features = np.asarray([feature_row(row, source_names, number) for number in all_numbers()], dtype=np.float32)
    probabilities = model.predict_proba(features)[:, 1]
    return tuple(number for _score, number in sorted(zip(probabilities, all_numbers()), key=lambda item: (-item[0], item[1])))


def row_from_sources(
    sources: Sequence[NumberSource],
    source_names: Sequence[str],
) -> dict[str, NumberSource]:
    by_name = {source.name: source for source in sources}
    missing = [name for name in source_names if name not in by_name]
    if missing:
        raise ValueError(f"current residual sources missing: {missing}")
    return {name: by_name[name] for name in source_names}


def feature_row(row: Mapping[str, NumberSource], source_names: Sequence[str], number: int) -> list[float]:
    positions = [rank_position(row[name].ranked_numbers, number) for name in source_names]
    values = static_features(number)
    values.extend(rank_features(positions, len(source_names)))
    values.extend(source_rank_features(positions))
    values.extend(neighbor_features(row, source_names, number))
    return values


def static_features(number: int) -> list[float]:
    return [
        number / float(KENO8_MAX_NUMBER),
        float(number % 2),
        (number % 10) / 9.0,
        ((number - 1) // 10) / 7.0,
        float(number <= 40),
    ]


def rank_features(positions: Sequence[int], source_count: int) -> list[float]:
    return [
        min(positions) / float(KENO8_MAX_NUMBER),
        mean(positions) / float(KENO8_MAX_NUMBER),
        pstdev(positions) / float(KENO8_MAX_NUMBER),
        *[sum(position <= cut for position in positions) / source_count for cut in TOP_CUTS],
    ]


def source_rank_features(positions: Sequence[int]) -> list[float]:
    values = []
    for position in positions:
        values.extend([(MISSING_RANK - position) / float(KENO8_MAX_NUMBER), float(position <= 12)])
    return values


def neighbor_features(row: Mapping[str, NumberSource], source_names: Sequence[str], number: int) -> list[float]:
    values = []
    for radius in NEAR_RADII:
        hits = sum(has_neighbor(row[name].ranked_numbers, number, radius) for name in source_names)
        values.append(hits / len(source_names))
    return values


def has_neighbor(numbers: Sequence[int], number: int, radius: int) -> bool:
    ranked = set(numbers[:12])
    left = max(KENO8_MIN_NUMBER, number - radius)
    right = min(KENO8_MAX_NUMBER, number + radius)
    return any(candidate in ranked for candidate in range(left, right + 1) if candidate != number)


def rank_position(numbers: Sequence[int], number: int) -> int:
    try:
        return tuple(numbers).index(number) + 1
    except ValueError:
        return MISSING_RANK


def actual_numbers(row: Mapping[str, NumberSource]) -> frozenset[int]:
    actuals = {source.actual_numbers for source in row.values() if source.actual_numbers}
    if len(actuals) != 1:
        period = next(iter(row.values())).period
        raise ValueError(f"residual actual mismatch at {period}")
    return next(iter(actuals))


def validate_labels(labels: np.ndarray) -> None:
    unique = set(int(value) for value in labels.tolist())
    if unique != {0, 1}:
        raise ValueError(f"residual labels must contain both classes, got {sorted(unique)}")


def matrix_metadata(matrix: ResidualFeatureMatrix) -> dict[str, object]:
    return {
        "feature_shape": list(matrix.features.shape),
        "label_count": int(matrix.labels.shape[0]),
        "positive_labels": int(matrix.labels.sum()),
        "period_count": len(set(matrix.periods)),
        "source_names": list(matrix.source_names),
    }


def all_numbers() -> range:
    return range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1)
