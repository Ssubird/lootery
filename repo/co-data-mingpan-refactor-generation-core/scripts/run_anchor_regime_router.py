#!/usr/bin/env python
"""Run the non-production focused-anchor regime-routing experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.experiments.anchor_regime_router import run  # noqa: E402


def main() -> int:
    result = run(ROOT / "reports" / "focused_anchor_model" / "focused_anchor_model.json")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
