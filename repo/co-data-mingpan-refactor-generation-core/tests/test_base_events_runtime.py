from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


def _load_producer():
    path = Path(__file__).resolve().parents[1] / "experiments" / "base_events_producer" / "run.py"
    spec = importlib.util.spec_from_file_location("base_events_runtime_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_base_events_rejects_non_project_python(tmp_path: Path) -> None:
    producer = _load_producer()

    with pytest.raises(RuntimeError, match="setup_project_env.ps1"):
        producer.require_project_environment(tmp_path)


def test_base_events_accepts_project_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    producer = _load_producer()
    prefix = tmp_path / ".venv"
    prefix.mkdir()
    monkeypatch.setattr(producer.sys, "prefix", str(prefix))

    producer.require_project_environment(tmp_path)
