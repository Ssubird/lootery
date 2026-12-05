"""Three-line daily report construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from co_data_mingpan.config import AppConfig, CalibrationGateConfig
from co_data_mingpan.data.repositories import LotteryHistoryRepository, PredictDataRepository
from co_data_mingpan.evaluation.line_calibration import LineCalibration, calibrate_line
from co_data_mingpan.fusion.metrics import ticket_metric
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.source_set import SourceSet


PRIMARY_LINE_NAMES = {"mingpan_line", "data_line", "fusion_line"}
# Narrow pool kept for every existing consumer (dashboard card, legacy refresh
# validator, tests); the wide pool rides alongside it.
NARROW_POOL_WIDTH = 12
WIDE_POOL_WIDTH = 16


@dataclass(frozen=True)
class LineResult:
    key: str
    label: str
    pool12: tuple[int, ...]
    metric: Mapping[str, Any]
    method: str
    calibration: Mapping[str, Any] | None = None
    source: str = "native_source_set"
    config: Mapping[str, Any] | None = None
    # Wider shortlist alongside the 12-number one. Pool width costs nothing to widen
    # (it is a shortlist, not tickets) and it is the only lever that raises the pool's
    # hit count: E[hits] = width * 20/80, so 12 -> 16 lifts the expected hits from
    # 3.00 to 4.00 and P(>=5 of the pool hit) from 13.97% to 36.27%.
    pool: tuple[int, ...] = ()
    wide_metric: Mapping[str, Any] | None = None


def build_three_lines(config: AppConfig, sources: SourceSet) -> list[LineResult]:
    by_name = sources.by_name()
    metrics = line_metrics(sources, config.fusion.validation_window)
    wide_metrics = wide_line_metrics(sources, config.fusion.validation_window)
    historical_by_name = group_historical(sources.historical)
    current_target = str(target_block(config)["period"])
    calibrations = line_calibrations(
        historical_by_name,
        config.evaluation.calibration,
        target_period=current_target,
    )
    data_source_codex = any(source.family == "codex_stage2" for source in sources.current)
    data_method = "codex Stage2 weighted source" if data_source_codex else "native recency+frequency source"
    return [
        line_from_source("mingpan", "命盘线", by_name["mingpan_line"], metrics, calibrations, "native mingpan same-energy source", wide_metrics),
        line_from_source("data", "数据线", by_name["data_line"], metrics, calibrations, data_method, wide_metrics),
        line_from_source("fusion", "融合线", by_name["fusion_line"], metrics, calibrations, "mingpan and data weighted fusion", wide_metrics),
    ]


def group_historical(historical: Sequence[NumberSource]) -> dict[str, tuple[NumberSource, ...]]:
    grouped: dict[str, list[NumberSource]] = {}
    for source in historical:
        if source.name in PRIMARY_LINE_NAMES:
            grouped.setdefault(source.name, []).append(source)
    return {name: tuple(rows) for name, rows in grouped.items()}


def line_calibrations(
    historical_by_name: Mapping[str, Sequence[NumberSource]],
    config: CalibrationGateConfig,
    *,
    target_period: str,
) -> dict[str, LineCalibration]:
    result: dict[str, LineCalibration] = {}
    for name, rows in historical_by_name.items():
        calibration = calibrate_line(
            rows,
            holdout_size=config.holdout_size,
            bins=config.bins,
            target_period=target_period,
        )
        if calibration is not None:
            result[name] = calibration
    return result


def target_block(config: AppConfig) -> Mapping[str, Any]:
    rows = PredictDataRepository(config.paths.predict_data).rows()
    target = rows[-1]
    if target.get("numbers"):
        raise ValueError("predict data must end with an unsettled target row")
    return {"period": str(target["period"]), "date": target.get("date", "")}


def data_scope(config: AppConfig) -> dict[str, Any]:
    draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()
    rows = PredictDataRepository(config.paths.predict_data).rows()
    target = rows[-1]
    history = [row for row in rows[:-1] if row.get("numbers")]
    return {
        "history_count": len(draws),
        "predict_rows": len(rows),
        "same_chart_count": same_energy_count(target, history),
        "same_mutagen_count": same_mutagen_count(target, history),
    }


def line_from_source(
    key: str,
    label: str,
    source: Any,
    metrics: Mapping[str, Any],
    calibrations: Mapping[str, LineCalibration],
    method: str,
    wide_metrics: Mapping[str, Any] | None = None,
) -> LineResult:
    calibration = calibrations.get(source.name)
    return LineResult(
        key=key,
        label=label,
        pool12=source.top(NARROW_POOL_WIDTH),
        metric=metrics.get(source.name, {}),
        method=method,
        calibration=calibration.as_dict() if calibration is not None else None,
        pool=source.top(WIDE_POOL_WIDTH),
        wide_metric=(wide_metrics or {}).get(source.name, {}),
    )


def line_metrics(sources: SourceSet, window: int) -> dict[str, Mapping[str, Any]]:
    return _pool_metrics(sources, window, NARROW_POOL_WIDTH)


def wide_line_metrics(sources: SourceSet, window: int) -> dict[str, Mapping[str, Any]]:
    return _pool_metrics(sources, window, WIDE_POOL_WIDTH)


def _pool_metrics(sources: SourceSet, window: int, width: int) -> dict[str, Mapping[str, Any]]:
    actual = {source.period: source.actual_numbers for source in sources.historical if source.actual_numbers}
    recent_actual = recent_actual_map(actual, window)
    grouped: dict[str, dict[str, tuple[int, ...]]] = {}
    for source in sources.historical:
        if source.name not in PRIMARY_LINE_NAMES:
            continue
        grouped.setdefault(source.name, {})[source.period] = source.top(width)
    return {name: ticket_metric(tickets, recent_actual) for name, tickets in grouped.items()}


def recent_actual_map(actual: Mapping[str, frozenset[int]], window: int) -> dict[str, frozenset[int]]:
    periods = sorted(actual, key=int)[-window:]
    return {period: actual[period] for period in periods}


def same_energy_count(target: Mapping[str, Any], history: list[Mapping[str, Any]]) -> int:
    return sum(energy_key(row) == energy_key(target) for row in history)


def same_mutagen_count(target: Mapping[str, Any], history: list[Mapping[str, Any]]) -> int:
    target_mutagen = mutagen_key(target)
    return sum(mutagen_key(row) == target_mutagen for row in history)


def energy_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    daily = energy(row, "daily_energy")
    hourly = energy(row, "hourly_energy")
    return (daily.get("stem"), daily.get("branch"), hourly.get("stem"), hourly.get("branch"))


def mutagen_key(row: Mapping[str, Any]) -> frozenset[Any]:
    daily = energy(row, "daily_energy")
    hourly = energy(row, "hourly_energy")
    return frozenset([*list(daily.get("mutagen") or []), *list(hourly.get("mutagen") or [])])


def energy(row: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = row.get(key) or {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping in period {row.get('period')}")
    return value
