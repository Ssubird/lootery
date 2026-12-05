"""One-shot launcher for LotteryGPT Console (claude_方案 v7).

Starts the worker as a subprocess, the FastAPI server in the foreground, opens
the browser, and tears the worker down cleanly on Ctrl+C.

Usage:
    python -m webapp.run                  # default: 127.0.0.1:8765
    python -m webapp.run --port 9000      # custom port
    python -m webapp.run --no-browser     # don't auto-open browser
    python -m webapp.run --no-worker      # skip worker (server only)
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from webapp.config import DEFAULT_HOST, DEFAULT_PORT, ROOT, SERVER_PID, WORKER_PID, ensure_runtime_dirs

log = logging.getLogger("webapp.run")

BROWSER_DELAY_SEC = 2.0
WORKER_GRACEFUL_TIMEOUT_SEC = 5.0


def _write_pid(path: Path, pid: int) -> None:
    path.write_text(str(pid), encoding="ascii")


def _remove_pid(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return


def _ensure_registry() -> None:
    registry_path = ROOT / "reports" / "experiments" / "registry.json"
    if registry_path.exists():
        return
    log.info("Registry missing, bootstrapping via scripts/init_registry.py")
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "init_registry.py")],
        check=False,
    )


def _spawn_worker() -> subprocess.Popen:
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    kwargs: dict[str, object] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    worker = subprocess.Popen(
        [sys.executable, "-m", "webapp.worker"],
        cwd=str(ROOT),
        env=env,
        **kwargs,
    )
    _write_pid(WORKER_PID, worker.pid)
    return worker


def _browser_command(url: str) -> list[str]:
    if os.name == "nt":
        return ["cmd", "/c", "start", "", url]
    if sys.platform == "darwin":
        return ["open", url]
    return ["xdg-open", url]


def _open_browser_when_ready(url: str) -> None:
    time.sleep(BROWSER_DELAY_SEC)
    log.info("Opening browser at %s", url)
    try:
        kwargs: dict[str, object] = {"cwd": str(ROOT)}
        if os.name == "nt":
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
            )
        subprocess.Popen(_browser_command(url), **kwargs)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not open browser automatically: %s", exc)


def _shutdown_worker(worker: subprocess.Popen) -> None:
    if worker.poll() is not None:
        _remove_pid(WORKER_PID)
        return
    log.info("Stopping worker (pid=%s)", worker.pid)
    try:
        if os.name == "nt":
            worker.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        else:
            worker.terminate()
    except Exception:  # noqa: BLE001
        worker.terminate()
    try:
        worker.wait(timeout=WORKER_GRACEFUL_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        log.warning("Worker did not exit cleanly, killing")
        worker.kill()
        worker.wait(timeout=2)
    _remove_pid(WORKER_PID)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-shot launcher for LotteryGPT Console")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true", help="skip auto-open browser")
    parser.add_argument("--no-worker", action="store_true", help="skip worker spawn")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    ensure_runtime_dirs()
    _ensure_registry()
    _write_pid(SERVER_PID, os.getpid())

    worker: subprocess.Popen | None = None
    try:
        if not args.no_worker:
            worker = _spawn_worker()
            log.info("Worker spawned (pid=%s)", worker.pid)

        url = f"http://{args.host}:{args.port}/"
        if not args.no_browser:
            threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

        log.info("Starting server at %s (Ctrl+C to stop)", url)
        import uvicorn

        uvicorn.run(
            "webapp.server:app",
            host=args.host,
            port=args.port,
            reload=False,
            log_level=args.log_level.lower(),
        )
    except KeyboardInterrupt:
        log.info("Received Ctrl+C, shutting down")
    finally:
        if worker is not None:
            _shutdown_worker(worker)
        _remove_pid(SERVER_PID)
    return 0


if __name__ == "__main__":
    sys.exit(main())
