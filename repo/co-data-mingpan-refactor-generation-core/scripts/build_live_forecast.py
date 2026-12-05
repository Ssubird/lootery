#!/usr/bin/env python3
"""Build live forecast for the latest unsettled period.

Usage:
    python scripts/build_live_forecast.py
    python scripts/build_live_forecast.py --daily reports/daily_keno8/keno8_daily_prediction_report.json --output reports/daily_keno8/keno8_live_forecast.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.predict.live_forecast import (
    DEFAULT_CROSS_BONUS,
    DEFAULT_MAX_EXPLORATION,
    DEFAULT_MAX_MAIN,
    LiveForecastConfig,
    build_live_forecast,
    write_live_forecast,
)
from co_data_mingpan.domain.selection import PRODUCTION_MAX_SHARED_NUMBERS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live forecast builder")
    parser.add_argument("--daily", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json")
    parser.add_argument("--max-main", type=int, default=DEFAULT_MAX_MAIN)
    parser.add_argument("--max-exploration", type=int, default=DEFAULT_MAX_EXPLORATION)
    parser.add_argument("--max-shared-numbers", type=int, default=PRODUCTION_MAX_SHARED_NUMBERS)
    parser.add_argument("--cross-bonus", type=float, default=DEFAULT_CROSS_BONUS)
    args = parser.parse_args(argv)
    config = LiveForecastConfig(
        daily_report_path=args.daily,
        output_path=args.output,
        max_main_tickets=args.max_main,
        max_exploration_tickets=args.max_exploration,
        max_shared_numbers=args.max_shared_numbers,
        cross_line_consensus_bonus=args.cross_bonus,
    )
    payload = build_live_forecast(config)
    write_live_forecast(payload, args.output)
    print(f"[OK] live forecast period={payload['period']}  candidates={payload['candidate_pool_size']}  main={len(payload['main'])}  exploration={len(payload['exploration'])}")
    print(f"[OK] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
