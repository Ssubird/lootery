#!/usr/bin/env python3
"""Settle frozen production surfaces and freeze the current target."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.config import load_config  # noqa: E402
from co_data_mingpan.settlement_runtime import run_cycle  # noqa: E402

DEFAULT_STATE_DIR = ROOT / "reports" / "forward_registry" / "production_surfaces"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "keno8.yaml")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    report = run_cycle(
        config,
        snapshot_dir=args.state_dir / "forecasts",
        registry_path=args.state_dir / "settlements.jsonl",
        daily_report_path=ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json",
        artifact_pointer_path=ROOT / "reports" / "experiments" / "pointers" / "policy_rows.json",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = args.output_dir / "update_settlement_summary.json"
    summary.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
