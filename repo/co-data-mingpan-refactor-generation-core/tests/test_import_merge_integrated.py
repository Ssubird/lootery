from pathlib import Path
from dataclasses import replace

from co_data_mingpan.config import load_config
from co_data_mingpan.data.chart_merge import merge_prediction_data
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.data.importers import build_legacy_import_plan
from co_data_mingpan.fusion.backtest import backtest_sources
from co_data_mingpan.pipeline.integrated import PipelineOptions, run_integrated
from co_data_mingpan.sources.source_set import build_source_set


SAMPLE_CONFIG = Path("config") / "keno8.sample.yaml"
SAMPLE_PREDICT_DATA = Path("data/sample/keno8_predict_data.sample.json")


def test_merge_prediction_data(tmp_path: Path) -> None:
    config = load_config(SAMPLE_CONFIG)
    output = tmp_path / "keno8_predict_data.json"
    next_chart = tmp_path / "keno8_next_chart.json"
    write_json(next_chart, read_json(SAMPLE_PREDICT_DATA)[-1])
    summary = merge_prediction_data(
        charts_lite_path=config.paths.charts_lite,
        interim_charts_path=config.paths.charts_lite,
        next_chart_path=next_chart,
        output_path=output,
        history_limit=5,
    )
    assert output.exists()
    assert summary.merged_history_count == 5
    assert summary.target_period == "2026122"


def test_import_legacy_plan_has_focused_files() -> None:
    config = load_config(Path("config") / "keno8.yaml")
    labels = {item.label for item in build_legacy_import_plan(config)}
    assert "raw_history" in labels
    assert "interim_charts" in labels
    assert "archive_three_line" in labels
    assert "codex_stage2:prediction_report.json" in labels


def test_integrated_pipeline_sample_skip_charts(tmp_path: Path) -> None:
    config = load_config(SAMPLE_CONFIG)
    config = replace(
        config,
        paths=replace(
            config.paths,
            predict_data=tmp_path / "keno8_predict_data.json",
            next_chart=tmp_path / "keno8_next_chart.json",
            generated_charts_lite=config.paths.charts_lite,
            generated_charts_full=config.paths.charts_full,
            reports_dir=tmp_path / "reports",
        ),
    )
    write_json(config.paths.next_chart, read_json(SAMPLE_PREDICT_DATA)[-1])
    options = PipelineOptions(
        import_legacy=False,
        update_history=False,
        skip_charts=True,
        full_limit=None,
        history_limit=40,
        backtest_window=4,
    )
    summary = run_integrated(config, options)
    assert Path(summary.daily_json).exists()
    assert Path(summary.residual_json).exists()
    assert summary.merge.merged_history_count == 40


def test_backtest_includes_archive_three_line(sample_runtime) -> None:
    config, sources = sample_runtime
    report = backtest_sources(config, sources, 40)
    assert report["sources"]["archive_fusion_line"]["avg"] == 3.925
