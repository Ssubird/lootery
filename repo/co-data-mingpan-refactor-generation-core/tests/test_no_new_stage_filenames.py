from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

from co_data_mingpan.experiments_catalog import catalog

ROOT = Path(__file__).resolve().parents[1]
STAGE_FILENAME = re.compile(r"^stage\d+.*\.py$")
RUN_STAGE_FILENAME = re.compile(r"^run_stage\d+.*\.py$")


def test_src_has_no_numbered_stage_filenames() -> None:
    actual = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "src").rglob("*.py")
        if STAGE_FILENAME.fullmatch(path.name)
    }

    assert actual == set()


def test_scripts_have_no_numbered_stage_entrypoints() -> None:
    actual = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "scripts").rglob("*.py")
        if RUN_STAGE_FILENAME.fullmatch(path.name)
    }

    assert actual == set()


def test_production_dispatch_uses_responsibility_named_scripts() -> None:
    catalog_scripts = {
        item
        for spec in catalog.CATALOG
        for item in spec.cmd
        if item.startswith("scripts/") and item.endswith(".py")
    }
    refresh = _load_analysis_refresh()
    refresh_scripts = {step.script for step in refresh.PRODUCTION_REFRESH_STEPS}

    assert not [
        script
        for script in sorted(catalog_scripts | refresh_scripts)
        if STAGE_FILENAME.fullmatch(Path(script).name.removeprefix("run_"))
    ]


def test_active_decision_router_has_no_numbered_architecture_names() -> None:
    active_files = (
        ROOT / "webapp" / "services" / "console" / "cards_decision.py",
        ROOT / "webapp" / "services" / "console" / "loader.py",
        ROOT / "webapp" / "services" / "console" / "production_router.py",
    )
    numbered_roles = re.compile(r"stage(?:39|40|52|191|192|193)", re.IGNORECASE)

    matches = {
        path.relative_to(ROOT).as_posix(): sorted(set(numbered_roles.findall(path.read_text(encoding="utf-8"))))
        for path in active_files
        if numbered_roles.search(path.read_text(encoding="utf-8"))
    }

    assert matches == {}


def _load_analysis_refresh():
    path = ROOT / "scripts" / "run_analysis_one_click_refresh.py"
    spec = importlib.util.spec_from_file_location("stage_filename_refresh_scan", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
