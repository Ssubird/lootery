from __future__ import annotations

from pathlib import Path

import pytest

from scripts import run_derivative_refresh as refresh


def _paths(tmp_path: Path) -> refresh.RefreshPaths:
    return refresh._refresh_paths(tmp_path, "test")


def test_project_python_uses_windows_venv_interpreter(tmp_path: Path) -> None:
    python_exe = tmp_path / ".venv" / "Scripts" / "python.exe"
    python_exe.parent.mkdir(parents=True)
    python_exe.touch()

    assert refresh._project_python(tmp_path) == str(python_exe)


def test_project_python_rejects_missing_environment(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="setup_project_env.ps1"):
        refresh._project_python(tmp_path)


def test_child_environment_disables_user_site(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONHOME", "polluted")
    env = refresh._child_env()

    assert "PYTHONHOME" not in env
    assert env["PYTHONNOUSERSITE"] == "1"


def test_all_derivative_steps_use_project_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(refresh, "_project_python", lambda: "PROJECT_PYTHON")
    paths = _paths(tmp_path)

    commands = (
        refresh._base_events_command(paths),
        refresh._residual_memory_command(paths),
        refresh._policy_rows_command(paths),
    )

    assert {command[0] for command in commands} == {"PROJECT_PYTHON"}
