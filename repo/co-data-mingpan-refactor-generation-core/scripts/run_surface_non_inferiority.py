#!/usr/bin/env python3
"""Write the lockbox-safe ScoreSurface migration report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.config import load_config  # noqa: E402
from co_data_mingpan.evaluation.lockbox_gateway import load_research_history  # noqa: E402
from co_data_mingpan.evaluation.surface_non_inferiority import build_report  # noqa: E402
from co_data_mingpan.sources.source_set import build_source_set  # noqa: E402

REPORT_NAME = "surface_non_inferiority.json"
EXPERIMENT_ID = "score-surface-non-inferiority-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "keno8.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    history = load_research_history(
        config.paths.raw_history,
        experiment_id=EXPERIMENT_ID,
        audit_log=config.evaluation.lockbox.audit_log,
        last_n_periods=config.evaluation.lockbox.size,
    )
    sources = build_source_set(config)
    report = build_report(
        sources.historical,
        development_periods=history.development_periods,
        target_period=sources.current[0].period,
        lockbox_periods=history.locked_periods,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / REPORT_NAME
    destination.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"ok": True, "report": str(destination)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
