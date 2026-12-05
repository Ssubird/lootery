"""Focused integrated Keno8 pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from co_data_mingpan.config import AppConfig
from co_data_mingpan.data.chart_merge import MergeSummary, merge_prediction_data
from co_data_mingpan.data.history_update import HistoryUpdateSummary, update_keno8_history
from co_data_mingpan.data.importers import ImportSummary, import_legacy_inputs
from co_data_mingpan.mingpan.charts import generate_full_charts, generate_next_chart
from co_data_mingpan.fusion.backtest import backtest_sources
from co_data_mingpan.fusion.source_set import build_runtime_source_set
from co_data_mingpan.reports.daily import build_daily_report, write_daily_report
from co_data_mingpan.reports.residual import write_residual_report
from co_data_mingpan.data.json_io import write_json


@dataclass(frozen=True)
class PipelineOptions:
    import_legacy: bool
    update_history: bool
    skip_charts: bool
    full_limit: int | None
    history_limit: int | None
    backtest_window: int


@dataclass(frozen=True)
class PipelineSummary:
    imported: ImportSummary | None
    history_update: HistoryUpdateSummary | None
    full_chart_count: int | None
    merge: MergeSummary
    daily_json: str
    residual_json: str
    backtest_json: str


def run_integrated(config: AppConfig, options: PipelineOptions) -> PipelineSummary:
    imported = import_legacy_inputs(config) if options.import_legacy else None
    history_update = update_keno8_history(output_path=config.paths.raw_history) if options.update_history else None
    full_chart_count = None
    if not options.skip_charts:
        full_chart_count = len(generate_full_charts(config, limit=options.full_limit))
        generate_next_chart(config)
    merge = merge_configured(config, options.history_limit)
    sources = build_runtime_source_set(config)
    daily_paths = write_daily_report(config, build_daily_report(config, sources))
    residual_paths = write_residual_report(config, sources)
    backtest_path = config.paths.reports_dir / "fusion_meta_experiment" / "keno8_source_backtest.json"
    write_json(backtest_path, backtest_sources(config, sources, options.backtest_window))
    return PipelineSummary(
        imported=imported,
        history_update=history_update,
        full_chart_count=full_chart_count,
        merge=merge,
        daily_json=daily_paths["json"],
        residual_json=residual_paths["json"],
        backtest_json=str(backtest_path),
    )


def merge_configured(config: AppConfig, history_limit: int | None = None) -> MergeSummary:
    return merge_prediction_data(
        charts_lite_path=config.paths.generated_charts_lite,
        interim_charts_path=config.paths.interim_charts,
        next_chart_path=config.paths.next_chart,
        output_path=config.paths.predict_data,
        history_limit=history_limit,
    )
