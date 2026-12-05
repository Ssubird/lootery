#!/usr/bin/env python3
"""Retrain the ticket verifier and persist it for later forecasts.

This is the manual half of the split the one-click refresh relies on: the daily
chain ingests the new draw, refreshes the derivative artifacts and scores the
open period with the model saved here, and the model itself only changes when
this command runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from co_data_mingpan.artifact_pointer import resolve  # noqa: E402
from co_data_mingpan.predict import verifier_model  # noqa: E402
from co_data_mingpan.predict.live_gbm_forecast import GbmLiveForecastConfig, train  # noqa: E402

POINTER_DIR = ROOT / "reports" / "experiments" / "pointers"
DEFAULT_MODEL_DIR = ROOT / "models" / "verifier"
DEFAULT_DAILY = ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json"


def _pointer(component: str) -> Path:
    return resolve(component, pointer_dir=POINTER_DIR, root=ROOT).resolved_path(root=ROOT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit and persist the ticket verifier")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--daily-report", type=Path, default=DEFAULT_DAILY)
    parser.add_argument("--classifier-seed", type=int, default=42)
    args = parser.parse_args(argv)

    config = GbmLiveForecastConfig(
        history_path=ROOT / "data" / "raw" / "keno8_history.json",
        daily_report_path=args.daily_report,
        policy_rows_path=_pointer("policy_rows"),
        base_events_path=_pointer("base_events"),
        residual_memory_path=_pointer("residual_memory"),
        output_dir=args.model_dir,
        model_dir=args.model_dir,
        classifier_seed=int(args.classifier_seed),
    )
    model = train(config)
    path = verifier_model.save(model, args.model_dir)

    print("[OK] verifier retrained")
    print(f"  trained_through : {model.trained_through}")
    print(f"  training_periods: {model.training_periods[0]} - {model.training_periods[1]}")
    print(f"  training_pairs  : {model.training_pairs}")
    print(f"  features        : {len(model.feature_index)}")
    print(f"  rules           : {model.rules_fingerprint[:12]}")
    print(f"  saved           : {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
