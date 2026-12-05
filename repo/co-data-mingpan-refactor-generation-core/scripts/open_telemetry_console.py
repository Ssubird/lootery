"""Bulletproof one-click launcher for the local OneMaster Telemetry Console.

Checks if 127.0.0.1:8765 is already serving /telemetry/. If not, spawns
`uvicorn webapp.server:app --host 127.0.0.1 --port 8765` in the background,
waits until HTTP 200 is confirmed (bypassing any system HTTP proxy), and
opens http://127.0.0.1:8765/telemetry/ in the default browser.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8765
URL = f"http://{HOST}:{PORT}/telemetry/"
REPO = Path(__file__).resolve().parents[1]
LOG_PATH = REPO / "data" / "runtime" / "telemetry_server.log"


def is_server_ready(timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=timeout):
            pass
    except OSError:
        return False
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(URL, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_server() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(LOG_PATH, "a", encoding="utf-8", errors="replace")
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "webapp.server:app",
        "--host",
        HOST,
        "--port",
        str(PORT),
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )
    subprocess.Popen(
        cmd,
        cwd=str(REPO),
        stdout=log_file,
        stderr=log_file,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True,
    )


def main() -> int:
    no_browser = "--no-browser" in sys.argv
    if not is_server_ready(timeout=0.8):
        print("[1/2] Starting local OneMaster telemetry server on 127.0.0.1:8765 ...")
        start_server()
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if is_server_ready(timeout=0.8):
                break
            time.sleep(0.25)
        else:
            print(f"[ERROR] Server did not become ready within 25s. Check log: {LOG_PATH}")
            return 1
    else:
        print("[1/2] Local OneMaster telemetry server is already running.")

    print(f"[2/2] Telemetry console ready at {URL}")
    if not no_browser:
        try:
            os.startfile(URL)  # type: ignore[attr-defined]
        except Exception:
            webbrowser.open(URL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
