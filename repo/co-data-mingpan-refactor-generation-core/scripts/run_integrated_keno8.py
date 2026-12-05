#!/usr/bin/env python3
"""Thin focused integrated Keno8 entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _entry import prepend_global_args
from co_data_mingpan.cli import main


if __name__ == "__main__":
    raise SystemExit(main(prepend_global_args("integrated", sys.argv[1:])))
