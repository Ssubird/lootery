#!/usr/bin/env python3
"""Run the focused-anchor top-five band-compression study."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.experiments.anchor_compression import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--focused-anchor", type=Path, default=ROOT / "reports/focused_anchor_model/focused_anchor_model.json")
    parser.add_argument("--history", type=Path, default=ROOT / "data/raw/keno8_history.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/anchor_compression")
    parser.add_argument("--publish-fixed", action="store_true")
    args = parser.parse_args()
    output = args.output_dir / "report.json"
    payload = run(args.focused_anchor, args.history, output)
    fixed = ROOT / "reports/anchor_compression/report.json"
    if args.publish_fixed and output.resolve() != fixed.resolve():
        run(args.focused_anchor, args.history, fixed)
    print(json.dumps({"best": payload["leaderboard"][0], "current": payload["current"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
