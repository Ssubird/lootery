#!/usr/bin/env python3
"""Run the live GBM forecast for the next unsettled period.

Backbone inputs resolve only through explicit, content-hashed pointers.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.artifact_pointer import resolve
from co_data_mingpan.predict.live_gbm_forecast import GbmLiveForecastConfig, run


POINTER_DIR = ROOT / "reports" / "experiments" / "pointers"


def _resolve_component(component: str) -> Path:
    return resolve(component, pointer_dir=POINTER_DIR, root=ROOT).resolved_path(root=ROOT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live GBM forecast runner")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument(
        "--daily-report",
        type=Path,
        default=ROOT / "reports" / "daily_keno8" / "keno8_daily_prediction_report.json",
    )
    parser.add_argument(
        "--policy-rows",
        type=Path,
        default=None,
        help="默认从指针 pointers/policy_rows.json 解析",
    )
    parser.add_argument(
        "--base-events",
        type=Path,
        default=None,
        help="默认从指针 pointers/base_events.json 解析",
    )
    parser.add_argument(
        "--residual-memory",
        type=Path,
        default=None,
        help="默认从指针 pointers/residual_memory.json 解析",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "experiments" / "live_forecast",
    )
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "verifier",
                        help="持久化 verifier 模型目录；预测只加载不重训")
    parser.add_argument("--topk-size", type=int, default=30)
    parser.add_argument("--max-main", type=int, default=5)
    parser.add_argument("--max-exploration", type=int, default=2)
    args = parser.parse_args(argv)

    policy_rows = args.policy_rows or _resolve_component("policy_rows")
    base_events = args.base_events or _resolve_component("base_events")
    residual_memory = args.residual_memory or _resolve_component("residual_memory")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("ecf.live_gbm_forecast").info(
        "policy_rows=%s base_events=%s residual_memory=%s",
        policy_rows,
        base_events,
        residual_memory,
    )

    config = GbmLiveForecastConfig(
        history_path=args.history,
        daily_report_path=args.daily_report,
        policy_rows_path=policy_rows,
        base_events_path=base_events,
        residual_memory_path=residual_memory,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        topk_size=args.topk_size,
        max_main_tickets=args.max_main,
        max_exploration_tickets=args.max_exploration,
    )

    payload = run(config)
    print("[OK] live GBM forecast finished")
    print(f"  target_period: {payload['target_period']}")
    print(f"  candidates: {payload['candidate_pool_size']}")
    print(f"  model trained through: {payload['model_trained_through']} "
          f"({payload['training_pairs']} pairs, fitted {payload['model_trained_at']})")
    print(f"  scoring_seconds: {payload['scoring_seconds']}")
    portfolio = payload["portfolio"]
    print(f"  main tickets ({len(portfolio['main'])}):")
    for idx, entry in enumerate(portfolio["main"], 1):
        print(f"    main#{idx}: {entry['ticket']}  score={entry['verifier_score']:.4f}  src={entry['source_layer']}")
    print(f"  exploration tickets ({len(portfolio['exploration'])}):")
    for idx, entry in enumerate(portfolio["exploration"], 1):
        print(f"    explo#{idx}: {entry['ticket']}  score={entry['verifier_score']:.4f}  src={entry['source_layer']}")
    print(f"[OK] wrote {args.output_dir}/live_forecast.json + daily_forecast.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
