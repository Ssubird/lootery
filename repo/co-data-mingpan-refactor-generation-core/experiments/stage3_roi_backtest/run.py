"""Run leak-free Xuan5 ROI walk-forward backtests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.data.repositories import LotteryHistoryRepository
from co_data_mingpan.evaluation.baselines import BaselineConfig, builtin_rankers
from co_data_mingpan.evaluation.roi_backtest import RoiBacktestConfig, markdown_roi_report, run_roi_walk_forward


DEFAULT_STRATEGIES = (
    "baseline_random_seeded",
    "baseline_hot_w32",
    "baseline_cold_w32",
    "baseline_omission_gap",
    "baseline_recent_decay_hl20",
    "baseline_hot_cold_blend_w32",
)


def resolve_rankers(names: tuple[str, ...]):
    raw = builtin_rankers(BaselineConfig(windows=(16, 32, 64)))
    available = {f"baseline_{name}": ranker for name, ranker in raw.items()}
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(f"unknown strategies: {missing}. Available: {sorted(available)}")
    return {name: available[name] for name in names}


def parse_strategies(value: str | None) -> tuple[str, ...]:
    if not value:
        return DEFAULT_STRATEGIES
    return tuple(part.strip() for part in value.split(",") if part.strip())


def run(
    config_path: str,
    output_dir: Path,
    strategies: tuple[str, ...],
    backtest_config: RoiBacktestConfig,
) -> dict[str, object]:
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()
    report = run_roi_walk_forward(draws, resolve_rankers(strategies), backtest_config)
    json_path = output_dir / "stage3_roi_backtest_report.json"
    md_path = output_dir / "stage3_roi_backtest_summary.md"
    write_json(json_path, report)
    md_path.write_text(markdown_roi_report(report), encoding="utf-8")
    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "period_count": report["period_count"],
        "first_period": report["first_period"],
        "last_period": report["last_period"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--window", type=int, default=200)
    parser.add_argument("--min-train-periods", type=int, default=64)
    parser.add_argument("--strategies", help="Comma-separated baseline strategy names.")
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--single-count", type=int, default=12)
    parser.add_argument("--candidate-count", type=int, default=3000)
    parser.add_argument("--dantuo-dan-count", type=int, default=2)
    parser.add_argument("--dantuo-tuo-count", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage3_roi_backtest")
    args = parser.parse_args(argv)
    result = run(
        config_path=args.config,
        output_dir=args.output_dir,
        strategies=parse_strategies(args.strategies),
        backtest_config=RoiBacktestConfig(
            window=args.window,
            min_train_periods=args.min_train_periods,
            multiplier=args.multiplier,
            single_count=args.single_count,
            candidate_count=args.candidate_count,
            dantuo_dan_count=args.dantuo_dan_count,
            dantuo_tuo_count=args.dantuo_tuo_count,
        ),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
