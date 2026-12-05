"""Tests for one-shot launcher (webapp/run.py)."""
from __future__ import annotations

from pathlib import Path

import pytest


def test_module_imports() -> None:
    """Smoke test: module loads without side effects."""
    import webapp.run as run
    assert hasattr(run, "main")
    assert hasattr(run, "_spawn_worker")
    assert hasattr(run, "_shutdown_worker")


def test_main_no_browser_no_worker_uses_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    """With --no-worker --no-browser, main() should call uvicorn.run with the
    expected args and not spawn anything."""
    import webapp.run as run

    captured = {}

    def fake_uvicorn_run(target, host, port, reload, log_level):
        captured["target"] = target
        captured["host"] = host
        captured["port"] = port
        raise KeyboardInterrupt  # simulate Ctrl+C immediately

    import uvicorn
    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)
    # Block actual subprocess spawn
    monkeypatch.setattr(run, "_spawn_worker", lambda: (_ for _ in ()).throw(RuntimeError("should not spawn worker")))
    # Block registry bootstrap
    monkeypatch.setattr(run, "_ensure_registry", lambda: None)

    rc = run.main(["--no-browser", "--no-worker", "--port", "9999"])
    assert rc == 0
    assert captured["target"] == "webapp.server:app"
    assert captured["port"] == 9999


def test_open_browser_when_ready_uses_external_process(monkeypatch: pytest.MonkeyPatch) -> None:
    import webapp.run as run

    calls: list[list[str]] = []

    class DummyProcess:
        pass

    def fake_popen(args, **kwargs):  # noqa: ANN001
        calls.append(args)
        assert kwargs["cwd"] == str(run.ROOT)
        return DummyProcess()

    monkeypatch.setattr(run.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(run.time, "sleep", lambda _: None)
    run._open_browser_when_ready("http://127.0.0.1:8765/")
    assert calls == [run._browser_command("http://127.0.0.1:8765/")]


def test_start_bat_exists() -> None:
    bat = Path(__file__).resolve().parents[2] / "start.bat"
    assert bat.exists()
    content = bat.read_text(encoding="utf-8")
    assert "-m webapp.run" in content
    assert "PYTHON_EXE" in content
    assert ".venv\\Scripts\\python.exe" in content
    assert "C:\\Python313\\python.exe" not in content
