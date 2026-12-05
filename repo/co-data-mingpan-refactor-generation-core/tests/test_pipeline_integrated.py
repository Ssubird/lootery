"""Integration smoke for pipeline.integrated."""

from __future__ import annotations

from co_data_mingpan.pipeline.integrated import PipelineOptions, run_integrated


def test_run_integrated_skip_charts_writes_reports(sample_runtime, tmp_path) -> None:
    config, _ = sample_runtime
    options = PipelineOptions(
        import_legacy=False,
        update_history=False,
        skip_charts=True,
        full_limit=None,
        history_limit=None,
        backtest_window=8,
    )
    summary = run_integrated(config, options)
    assert summary.imported is None
    assert summary.history_update is None
    assert summary.full_chart_count is None
    assert summary.merge.merged_history_count >= 1
    assert summary.merge.target_period
    assert summary.daily_json.endswith("keno8_daily_prediction_report.json")
    assert summary.residual_json.endswith(".json")
    assert summary.backtest_json.endswith("keno8_source_backtest.json")
