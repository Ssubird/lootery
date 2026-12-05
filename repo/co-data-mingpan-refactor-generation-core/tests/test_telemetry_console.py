from __future__ import annotations

import importlib.util
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dashboard_json_contains_recent8_and_selection_basis() -> None:
    dashboard_path = REPO_ROOT / "docs" / "data" / "dashboard.json"
    assert dashboard_path.exists()
    data = json.loads(dashboard_path.read_text(encoding="utf-8"))

    # Recent 8 periods summary & per-period breakdown
    r8 = data.get("recent_8")
    assert isinstance(r8, dict)
    assert r8["n_draws"] == 8
    assert len(r8["rows"]) == 8
    assert "wheel6" in r8 and "dipole9" in r8 and "slots" in r8 and "line_means" in r8
    for row in r8["rows"]:
        assert len(row["tagged_wheel6"]) == 6
        assert len(row["tagged_neighbor3"]) == 3
        assert "line_hits" in row

    # Selection basis, residual line, and cold line preservation
    lt = data["live_target"]
    assert "selection_basis" in lt
    assert "source_lines" in lt

    sb = lt["selection_basis"]
    assert len(sb["core3_details"]) == 3
    assert len(sb["cold2_details"]) == 2
    assert "residual1_detail" in sb

    sl = lt["source_lines"]
    for key in ("core_fusion", "data_momentum", "bocpd_regime", "residual_line", "cold_line"):
        assert key in sl
        assert len(sl[key]["pick5"]) == 5
        assert len(sl[key]["pool12"]) == 12

    assert len(sl["residual_line"]["candidates_top8"]) >= 6
    assert len(sl["cold_line"]["cold50_top10"]) == 10
    assert len(sl["cold_line"]["cold80_top10"]) == 10
    assert len(sl["cold_line"]["cold365_top10"]) == 10


def test_telemetry_index_html_has_recent8_and_basis_sections() -> None:
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert 'id="recent8-kpis"' in html
    assert 'id="recent8-tbody"' in html
    assert 'id="basis-cards"' in html
    assert 'id="source-lines-panel"' in html
    assert 'id="residual-cands-panel"' in html
    assert 'id="cold-boards-panel"' in html
    assert "renderRecent8(" in html
    assert "renderSelectionBasis(" in html


def test_launcher_batch_is_pure_ascii_crlf() -> None:
    launcher_mod = _load_script_module("open_telemetry_console", "scripts/open_telemetry_console.py")
    assert callable(launcher_mod.is_server_ready)

    root_bat = REPO_ROOT.parents[1] / "launch_telemetry.bat"
    if root_bat.exists():
        raw = root_bat.read_bytes()
        assert all(b < 128 for b in raw), "launch_telemetry.bat must stay pure ASCII for cmd.exe safety"
        assert b"\r\n" in raw, "launch_telemetry.bat must use CRLF line endings"
