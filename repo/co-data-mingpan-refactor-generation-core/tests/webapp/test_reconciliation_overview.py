from __future__ import annotations

import json
from pathlib import Path

from webapp.services import reconciliation_overview


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_latest_reconciliation_marks_legacy_payload(tmp_path: Path, monkeypatch) -> None:
    archive = tmp_path / "archive"
    monkeypatch.setattr(reconciliation_overview, "ARCHIVE_DIR", archive)
    _write_json(
        archive / "2026200" / "reconciliation.json",
        {
            "period": "2026200",
            "stage52": {"available": True, "main": [{"ticket": [1, 2, 3, 4, 5]}]},
        },
    )

    payload = reconciliation_overview.latest_reconciliation()

    assert payload is not None
    assert payload["live_gbm_forecast"] == payload["stage52"]
    assert payload["legacy_schema"] == "reconciliation_stage52_v0"


def test_history_log_marks_legacy_stage52_field(tmp_path: Path, monkeypatch) -> None:
    log_path = tmp_path / "reconciliation.jsonl"
    monkeypatch.setattr(reconciliation_overview, "LOG_PATH", log_path)
    log_path.write_text(
        json.dumps({"period": "2026200", "stage52_main_max_hits": 4}) + "\n",
        encoding="utf-8",
    )

    rows = reconciliation_overview.history_log()

    assert rows[0]["live_gbm_main_max_hits"] == 4
    assert rows[0]["legacy_schema"] == "reconciliation_log_stage52_v0"


def test_current_reconciliation_remains_unmodified(tmp_path: Path, monkeypatch) -> None:
    archive = tmp_path / "archive"
    monkeypatch.setattr(reconciliation_overview, "ARCHIVE_DIR", archive)
    expected = {
        "period": "2026201",
        "live_gbm_forecast": {"available": True, "main": []},
    }
    _write_json(archive / "2026201" / "reconciliation.json", expected)

    assert reconciliation_overview.latest_reconciliation() == expected
