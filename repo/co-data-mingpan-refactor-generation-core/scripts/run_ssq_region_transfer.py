#!/usr/bin/env python3
"""Run the strict walk-forward SSQ region-transfer study."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.experiments.ssq_region_transfer import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=ROOT / "data/raw/multi_lottery/ssq_history.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/ssq_region_transfer/report.json")
    args = parser.parse_args()
    payload = run(args.history, args.output)
    print(json.dumps(payload["current"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
