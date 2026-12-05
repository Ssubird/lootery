from co_data_mingpan.reports.daily import build_daily_report


def test_daily_report_builds_without_archive(sample_runtime) -> None:
    config, sources = sample_runtime
    report = build_daily_report(config, sources)
    assert len(report["three_lines"]) == 3
    assert report["three_lines"][0]["label"] == "命盘线"
    assert report["three_lines"][0]["source"] == "archive_three_line"
    assert report["three_lines"][2]["pool12"] == [18, 19, 9, 8, 7, 20, 69, 6, 39, 17, 33, 43]
    assert report["three_lines"][2]["validation"]["avg"] == 3.925
    assert report["three_lines"][2]["validation"]["ge5"] == 13
    assert report["experiment_lines"][0]["source"] == "residual_attention"
    assert report["experiment_lines"][0]["source_note"] == "residual_attention_ml"
    gate = report["decision_gate"]
    assert gate["ticket_mode"] == "observation_only"
    calibration = gate["calibration"]
    assert calibration["reason"] == "calibration_evidence_incomplete"
    assert "line_0_producer_id" in calibration["failed_checks"]
    assert "line_0_brier_skill_score" in calibration["failed_checks"]
