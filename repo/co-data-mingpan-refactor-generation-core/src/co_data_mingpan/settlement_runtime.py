"""Production bridge from frozen ScoreSurfaces to UpdateController."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

from co_data_mingpan.config import AppConfig
from co_data_mingpan.data.repositories import LotteryHistoryRepository
from co_data_mingpan.forecast_snapshot import ForecastSnapshotStore, FrozenForecast, SURFACE_SOURCES
from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.score_surface import ScoreSurface
from co_data_mingpan.sources.source_set import build_source_set
from co_data_mingpan.sources.surface_calibration import RawLine
from co_data_mingpan.update_controller import UpdateController, UpdateDecision
from co_data_mingpan.update_registry import ForwardRegistry, SettlementProvenance


def run_cycle(
    config: AppConfig,
    *,
    snapshot_dir: Path,
    registry_path: Path,
    daily_report_path: Path,
    artifact_pointer_path: Path,
) -> dict[str, object]:
    _require_file(daily_report_path)
    _require_file(artifact_pointer_path)
    source_set = build_source_set(config)
    actuals = LotteryHistoryRepository(config.paths.raw_history).actual_map()
    store = ForecastSnapshotStore(snapshot_dir)
    registry = ForwardRegistry(registry_path)
    pending = _pending_periods(store.periods(), actuals, registry)
    decisions = [
        _settle_one(
            store.load(period),
            actuals[period],
            source_set.historical,
            registry_path,
        )
        for period in pending
    ]
    current_path = store.freeze(
        source_set.current,
        evidence_result_sha256=_sha256_file(daily_report_path),
        artifact_pointer_sha256=_sha256_file(artifact_pointer_path),
    )
    bootstrap = registry.count() == 0 and not decisions
    return {
        "kind": "production_update_settlement",
        "target_period": source_set.current[0].period,
        "settled_periods": [decision.period for decision in decisions],
        "decisions": [_decision_payload(decision) for decision in decisions],
        "current_forecast_snapshot": str(current_path),
        "bootstrap_no_prior_forecast": bootstrap,
        "medium_refit_required": bootstrap or any(decision.medium_refit for decision in decisions),
        "slow_retrain_required": any(decision.slow_retrain for decision in decisions),
        "slow_retrain_action": "challenger_only_manual_promote",
        "registry_count": registry.count(),
    }


def _settle_one(
    forecast: FrozenForecast,
    actual: frozenset[int],
    historical: Sequence[NumberSource],
    registry_path: Path,
) -> UpdateDecision:
    calibration_history = _calibration_history(historical, forecast)
    controller = UpdateController(
        registry_path=registry_path,
        calibration_history=calibration_history,
    )
    controller.freeze(forecast.sources)
    provenance = SettlementProvenance(
        evidence_result_sha256=forecast.evidence_result_sha256,
        surface_fingerprint=forecast.surface_fingerprint,
        artifact_pointer_sha256=forecast.artifact_pointer_sha256,
    )
    return controller.on_settled_period(
        forecast.period,
        actual,
        forecast.sources,
        provenance=provenance,
    )


def _calibration_history(
    historical: Sequence[NumberSource],
    forecast: FrozenForecast,
) -> Mapping[str, tuple[RawLine, ...]]:
    expected_models = {
        source.name: source.surface.model_hash
        for source in forecast.sources
        if source.surface is not None
    }
    grouped: dict[str, list[RawLine]] = {name: [] for name in SURFACE_SOURCES}
    for source in historical:
        surface = source.surface
        if not _eligible_history_source(source, surface, forecast, expected_models):
            continue
        grouped[source.name].append(RawLine(
            source=source.name,
            period=source.period,
            order=len(grouped[source.name]),
            scores=surface.raw_scores,
            actual=source.actual_numbers,
            model_hash=surface.model_hash,
            metadata=source.metadata,
        ))
    return {name: tuple(rows) for name, rows in grouped.items()}


def _eligible_history_source(
    source: NumberSource,
    surface: ScoreSurface | None,
    forecast: FrozenForecast,
    expected_models: Mapping[str, str],
) -> bool:
    if source.name not in SURFACE_SOURCES or surface is None or not source.actual_numbers:
        return False
    if int(source.period) >= int(forecast.period):
        return False
    return surface.model_hash == expected_models[source.name]


def _pending_periods(
    periods: Sequence[str],
    actuals: Mapping[str, frozenset[int]],
    registry: ForwardRegistry,
) -> tuple[str, ...]:
    settled = {str(row["period"]) for row in registry.records()}
    return tuple(
        period
        for period in periods
        if period in actuals and period not in settled
    )


def _decision_payload(decision: UpdateDecision) -> dict[str, object]:
    return {
        "period": decision.period,
        "fast_update": decision.fast_update,
        "medium_refit": decision.medium_refit,
        "slow_retrain": decision.slow_retrain,
        "drift_score": decision.drift_score,
        "reason": decision.reason,
    }


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"required settlement input missing: {path}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
