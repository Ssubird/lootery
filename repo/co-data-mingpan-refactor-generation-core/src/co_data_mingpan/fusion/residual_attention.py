"""Residual-attention line reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from co_data_mingpan.config import AppConfig
from co_data_mingpan.fusion.metrics import ticket_metric
from co_data_mingpan.sources.source_set import SourceSet


@dataclass(frozen=True)
class ResidualResult:
    pool12: tuple[int, ...]
    metric: Mapping[str, Any]
    source: str
    metadata: Mapping[str, Any]


def build_residual(config: AppConfig, sources: SourceSet) -> ResidualResult:
    by_name = sources.by_name()
    if "residual_attention_line" in by_name:
        source = by_name["residual_attention_line"]
        return ResidualResult(
            pool12=source.top(12),
            metric=residual_metric(sources, config.fusion.validation_window),
            source=source.family,
            metadata=dict(source.metadata or {}),
        )
    raise KeyError("missing residual_attention_line")


def build_residual_report(config: AppConfig, sources: SourceSet) -> dict[str, Any]:
    result = build_residual(config, sources)
    target_period = str(result_period(config))
    historical = {
        source.period: source.top(12)
        for source in sources.historical
        if source.name.startswith("codex_")
    }
    actual = {
        source.period: source.actual_numbers
        for source in sources.historical
        if source.actual_numbers
    }
    return {
        "line": "residual_attention",
        "source": result.source,
        # target_period tags which draw this pool12/pick5 is FOR, so it can be
        # reconciled against the actual result once the draw lands (改造计划 ③).
        "current": {
            "target_period": target_period,
            "pool12": list(result.pool12),
            "pool10": list(result.pool12[:10]),
            "pick5": list(result.pool12[:5]),
        },
        "metric": dict(result.metric),
        "feature_matrix": dict(result.metadata),
        "codex_source_backtest": ticket_metric(historical, actual),
    }


def result_period(config: AppConfig) -> str:
    from co_data_mingpan.data.repositories import PredictDataRepository

    return PredictDataRepository(config.paths.predict_data).target_period()


def residual_metric(sources: SourceSet, window: int) -> Mapping[str, Any]:
    tickets = {
        source.period: source.top(12)
        for source in sources.historical
        if source.name == "residual_attention_line"
    }
    actual = {
        source.period: source.actual_numbers
        for source in sources.historical
        if source.name == "residual_attention_line" and source.actual_numbers
    }
    periods = sorted(actual, key=int)[-window:]
    recent_actual = {period: actual[period] for period in periods}
    return ticket_metric(tickets, recent_actual)
