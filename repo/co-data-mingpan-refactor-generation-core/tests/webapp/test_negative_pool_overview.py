from pathlib import Path

from webapp.services import negative_pool_overview as overview


def test_build_returns_empty_when_archive_has_no_forecast(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(overview, "ARCHIVE_ROOT", tmp_path)
    assert overview.build()["exists"] is False


def test_build_shapes_current_pool(tmp_path, monkeypatch) -> None:
    forecast = tmp_path / "2026001" / "live_forecast.json"
    forecast.parent.mkdir()
    forecast.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(overview, "ARCHIVE_ROOT", tmp_path)
    monkeypatch.setattr(overview, "compute_from_live", lambda path: ("2026001", (10, 20, 30, 40, 50, 60)))
    monkeypatch.setattr(overview, "actual_for_period", lambda path, period: (10, 30, 70))

    result = overview.build("2026001")

    assert result["exists"] is True
    assert result["current_overlay"]["negative_pool"] == [10, 20, 30, 40, 50, 60]
    assert result["current_overlay"]["negative_gate_hits_in_actual"] == 2
    assert Path(forecast).exists()


def test_build_reports_missing_local_gate_as_unavailable(tmp_path, monkeypatch) -> None:
    forecast = tmp_path / "2026001" / "live_forecast.json"
    forecast.parent.mkdir()
    forecast.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(overview, "ARCHIVE_ROOT", tmp_path)

    def missing_gate(_path):
        raise FileNotFoundError("stage39 report is missing")

    monkeypatch.setattr(overview, "compute_from_live", missing_gate)

    result = overview.build("2026001")

    assert result["exists"] is False
    assert result["current_overlay"] is None
    assert result["unavailable_reason"] == "stage39 report is missing"


def test_build_does_not_fall_back_to_previous_archive_for_target(tmp_path, monkeypatch) -> None:
    forecast = tmp_path / "2026227" / "live_forecast.json"
    forecast.parent.mkdir()
    forecast.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(overview, "ARCHIVE_ROOT", tmp_path)

    result = overview.build("2026228")

    assert result["exists"] is False
    assert result["current_overlay"] is None


def test_build_does_not_fall_back_when_target_is_missing(tmp_path, monkeypatch) -> None:
    forecast = tmp_path / "2026227" / "live_forecast.json"
    forecast.parent.mkdir()
    forecast.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(overview, "ARCHIVE_ROOT", tmp_path)

    result = overview.build("")

    assert result["exists"] is False
    assert result["current_overlay"] is None


def test_build_uses_requested_archive_target(tmp_path, monkeypatch) -> None:
    old = tmp_path / "2026227" / "live_forecast.json"
    current = tmp_path / "2026228" / "live_forecast.json"
    old.parent.mkdir()
    current.parent.mkdir()
    old.write_text("{}", encoding="utf-8")
    current.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(overview, "ARCHIVE_ROOT", tmp_path)
    monkeypatch.setattr(overview, "compute_from_live", lambda path: (path.parent.name, (10, 20, 30, 40, 50, 60)))
    monkeypatch.setattr(overview, "actual_for_period", lambda path, period: None)

    result = overview.build("2026228")

    assert result["current_overlay"]["target_period"] == "2026228"


def test_build_rejects_archive_payload_with_wrong_target(tmp_path, monkeypatch) -> None:
    current = tmp_path / "2026228" / "live_forecast.json"
    current.parent.mkdir()
    current.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(overview, "ARCHIVE_ROOT", tmp_path)
    monkeypatch.setattr(overview, "compute_from_live", lambda path: ("2026227", (10, 20, 30, 40, 50, 60)))

    result = overview.build("2026228")

    assert result["exists"] is False
    assert result["current_overlay"] is None
