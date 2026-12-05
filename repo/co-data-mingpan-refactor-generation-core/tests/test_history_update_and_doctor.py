from dataclasses import replace
from pathlib import Path

import pytest

from co_data_mingpan.config import load_config
from co_data_mingpan.data.history_update import merge_records, parse_keno8_text
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.doctor import run_doctor
from helpers import SAMPLE_CONFIG, SAMPLE_PREDICT_DATA


def test_parse_keno8_text() -> None:
    row = "2026121 2026-05-11 02 16 18 19 26 32 33 38 39 42 49 50 52 54 60 61 63 65 72 78"
    records = parse_keno8_text(row)
    assert records[0]["period"] == "2026121"
    assert len(records[0]["numbers"]) == 20


def test_merge_records_rejects_conflicts() -> None:
    current = {"period": "2026121", "timestamp": "2026-05-11T00:00:00+00:00", "numbers": [1, 2]}
    incoming = {"period": "2026121", "timestamp": "2026-05-11T00:00:00+00:00", "numbers": [1, 3]}
    with pytest.raises(ValueError, match="history conflict"):
        merge_records([current], [incoming])


def test_doctor_sample_config(tmp_path: Path) -> None:
    config = load_config(SAMPLE_CONFIG)
    predict_data = tmp_path / "keno8_predict_data.json"
    next_chart = tmp_path / "keno8_next_chart.json"
    write_json(predict_data, read_json(SAMPLE_PREDICT_DATA))
    write_json(next_chart, read_json(SAMPLE_PREDICT_DATA)[-1])
    config = replace(config, paths=replace(config.paths, predict_data=predict_data, next_chart=next_chart))
    report = run_doctor(config)
    assert report["ok"]
    assert any(check["name"] == "codex_stage2_reports" for check in report["checks"])
    names = {check["name"]: check for check in report["checks"]}
    assert names["archive_three_line_report"]["ok"]
    assert "expected=2026121" in names["archive_three_line_report"]["detail"]
    assert names["target_period_consistency"]["ok"]


def test_doctor_rejects_stale_next_chart(tmp_path: Path) -> None:
    config = load_config(SAMPLE_CONFIG)
    predict_data = tmp_path / "keno8_predict_data.json"
    next_chart = tmp_path / "keno8_next_chart.json"
    write_json(predict_data, read_json(SAMPLE_PREDICT_DATA))
    write_json(next_chart, {**read_json(SAMPLE_PREDICT_DATA)[-1], "period": "2026121"})
    config = replace(config, paths=replace(config.paths, predict_data=predict_data, next_chart=next_chart))

    report = run_doctor(config)

    consistency = next(check for check in report["checks"] if check["name"] == "target_period_consistency")
    assert report["ok"] is False
    assert consistency["ok"] is False
    assert "next_chart" in consistency["detail"]
