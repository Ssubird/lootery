#!/usr/bin/env python3
"""Refresh current Keno8 data and the legacy three-line archive."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh Keno8 current data and daily report.")
    parser.add_argument("--skip-legacy", action="store_true")
    args = parser.parse_args()

    _run(
        [
            sys.executable,
            "-m",
            "co_data_mingpan.cli",
            "integrated",
            "--game",
            "keno8",
            "--update-history",
            "--backtest-window",
            "40",
        ]
    )
    if not args.skip_legacy:
        _run([sys.executable, "scripts/refresh_legacy_three_line.py", "--skip-data-update"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
