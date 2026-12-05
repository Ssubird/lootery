#!/usr/bin/env python3
"""Thin source backtest entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _entry import prepend_global_args
from co_data_mingpan.cli import main


if __name__ == "__main__":
    args = sys.argv[1:] if sys.argv[1:] else ["--window", "40"]
    if len(args) == 1 and not args[0].startswith("-"):
        args = ["--window", args[0]]
    raise SystemExit(main(prepend_global_args("backtest", args)))
