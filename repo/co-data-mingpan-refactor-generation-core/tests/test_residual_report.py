from co_data_mingpan.fusion.residual_attention import build_residual_report


def test_residual_report_shape_without_archive(sample_runtime) -> None:
    config, sources = sample_runtime
    report = build_residual_report(config, sources)
    assert report["current"]["pool12"]
    assert report["source"] == "residual_attention_ml"
    assert report["metric"]["n"] > 0
    assert report["feature_matrix"]["label_count"] > 0
    assert "codex_source_backtest" in report
