"""Run Stage0 leak-free baseline/source walk-forward evaluation.

Usage:
  python experiments/stage0_baseline/run.py --config config/keno8.sample.yaml --window 40
"""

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
from co_data_mingpan.evaluation.baselines import BaselineConfig, builtin_rankers, historical_baseline_sources
from co_data_mingpan.evaluation.walk_forward import events_from_sources, ranking_report, markdown_ranking_report
from co_data_mingpan.sources.source_set import build_source_set


def run(config_path: str, window: int, min_train_periods: int, output_dir: Path) -> dict[str, object]:
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    draws = LotteryHistoryRepository(config.paths.raw_history).settled_draws()

    baseline_sources = historical_baseline_sources(
        draws,
        min_train_periods=min_train_periods,
        config=BaselineConfig(),
    )
    events = events_from_sources(baseline_sources)

    source_error = None
    try:
        source_set = build_source_set(config)
        events.extend(events_from_sources(source_set.historical))
    except Exception as exc:
        source_error = f"{type(exc).__name__}: {exc}"

    report = ranking_report(events, window=window, baseline_name="baseline_random_seeded")
    report["source_build_error"] = source_error
    report["draw_count"] = len(draws)
    report["min_train_periods"] = min_train_periods

    json_path = output_dir / "stage0_baseline_report.json"
    md_path = output_dir / "stage0_baseline_summary.md"
    write_json(json_path, report)
    md_path.write_text(markdown_ranking_report(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path), "report": report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--window", type=int, default=40)
    parser.add_argument("--min-train-periods", type=int, default=24)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage0_baseline")
    args = parser.parse_args(argv)
    result = run(args.config, args.window, args.min_train_periods, args.output_dir)
    print(json.dumps({key: value for key, value in result.items() if key != "report"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
