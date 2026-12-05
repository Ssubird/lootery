"""Runtime source-set assembly for fusion-owned derived sources."""

from __future__ import annotations

from co_data_mingpan.config import AppConfig
from co_data_mingpan.fusion.residual_attention_ml import build_residual_line_bundle
from co_data_mingpan.sources.source_set import SourceSet, build_source_set


def build_runtime_source_set(config: AppConfig) -> SourceSet:
    base = build_source_set(config)
    residual = build_residual_line_bundle(
        current_sources=base.current,
        historical_sources=base.historical,
        validation_window=config.fusion.validation_window,
    )
    return SourceSet(
        current=(*base.current, residual.current),
        historical=(*base.historical, *residual.historical),
    )
