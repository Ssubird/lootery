import json

from webapp.services import daily_comparison


def test_builds_settled_daily_comparison(tmp_path, monkeypatch) -> None:
    archive = tmp_path / "archive" / "2026001"
    archive.mkdir(parents=True)
    (tmp_path / "history.json").write_text(
        json.dumps([{"period": "2026001", "numbers": [1, 3, 8]}]), encoding="utf-8"
    )
    (archive / "daily_prediction_report.json").write_text(
        json.dumps(
            {
                "target": {"period": "2026001", "date": "2026-01-01"},
                "three_lines": [
                    {"key": "fusion", "pick5": [1, 2, 3, 4, 5]},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(daily_comparison, "HISTORY_PATH", tmp_path / "history.json")
    monkeypatch.setattr(daily_comparison, "ARCHIVE_DIR", tmp_path / "archive")

    result = daily_comparison.build()

    assert result["count"] == 1
    row = result["rows"][0]
    assert row["period"] == "2026001"
    assert row["columns"][2][0]["hits"] == 2
    assert [cell["value"] for cell in row["columns"][2][0]["ticket"] if cell["hit"]] == ["01", "03"]
