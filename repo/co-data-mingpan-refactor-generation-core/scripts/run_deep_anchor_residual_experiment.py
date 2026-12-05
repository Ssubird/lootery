#!/usr/bin/env python3
"""Run the DeepSet-style Stage192 residual-offset experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.experiments.deep_anchor_residual import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/deep_anchor_residual")
    parser.add_argument("--publish-fixed", action="store_true")
    args = parser.parse_args()
    output = args.output_dir / "report.json"
    payload = run(output)
    fixed = ROOT / "reports/deep_anchor_residual/report.json"
    if args.publish_fixed and output.resolve() != fixed.resolve():
        run(fixed)
    print(json.dumps({"summaries": payload["summaries"], "current": payload["current"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
