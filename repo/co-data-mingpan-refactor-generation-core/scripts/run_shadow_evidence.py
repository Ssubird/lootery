#!/usr/bin/env python3
"""Run shadow evidence; ticket output remains gated by explicit promotion."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.anchor_pipeline.shadow_evidence_pipeline import main


if __name__ == "__main__":
    raise SystemExit(main())
