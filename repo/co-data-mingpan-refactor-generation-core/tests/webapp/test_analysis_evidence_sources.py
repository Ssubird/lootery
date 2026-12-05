from __future__ import annotations

import json
from pathlib import Path

import pytest

from webapp.services import (
    analysis_focused_anchor,
    analysis_shadow_evidence,
    analysis_source_anchor,
)


@pytest.mark.parametrize(
    "service",
    (analysis_source_anchor, analysis_focused_anchor, analysis_shadow_evidence),
)
def test_build_marks_legacy_report_as_historical(
    service,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = tmp_path / "current.json"
    legacy = tmp_path / "historical.json"
    legacy.write_text(json.dumps({"marker": "historical"}), encoding="utf-8")
    monkeypatch.setattr(service, "REPORT_PATH", current)
    monkeypatch.setattr(service, "LEGACY_REPORT_PATH", legacy)
    monkeypatch.setattr(service, "view_model", lambda payload, **options: {"payload": payload, **options})

    result = service.build()

    assert result["payload"] == {"marker": "historical"}
    assert result["report_path"] == legacy
    assert result["historical"] is True


@pytest.mark.parametrize(
    "service",
    (analysis_source_anchor, analysis_focused_anchor, analysis_shadow_evidence),
)
def test_build_prefers_responsibility_named_report(
    service,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = tmp_path / "current.json"
    legacy = tmp_path / "historical.json"
    current.write_text(json.dumps({"marker": "current"}), encoding="utf-8")
    legacy.write_text(json.dumps({"marker": "historical"}), encoding="utf-8")
    monkeypatch.setattr(service, "REPORT_PATH", current)
    monkeypatch.setattr(service, "LEGACY_REPORT_PATH", legacy)
    monkeypatch.setattr(service, "view_model", lambda payload, **options: {"payload": payload, **options})

    result = service.build()

    assert result["payload"] == {"marker": "current"}
    assert result["report_path"] == current
    assert result["historical"] is False
