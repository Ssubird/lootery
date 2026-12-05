"""Command line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.history_update import update_keno8_history
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.data.importers import build_legacy_import_plan, format_import_plan, import_legacy_inputs
from co_data_mingpan.doctor import run_doctor
from co_data_mingpan.mingpan.charts import generate_full_charts, generate_next_chart, validate_chart_inputs
from co_data_mingpan.fusion.backtest import backtest_sources
from co_data_mingpan.fusion.source_set import build_runtime_source_set
from co_data_mingpan.pipeline.integrated import PipelineOptions, merge_configured, run_integrated
from co_data_mingpan.reports.daily import build_daily_report, write_daily_report
from co_data_mingpan.reports.residual import write_residual_report


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.game != "keno8":
        raise ValueError("v1 only supports --game keno8")
    config = load_config(args.config)
    if args.command == "daily":
        return run_daily(config)
    if args.command == "backtest":
        return run_backtest(config, args.window)
    if args.command == "charts":
        return run_charts(config, args.mode, args.limit)
    if args.command == "merge":
        return run_merge(config, args.limit)
    if args.command == "import-legacy":
        return run_import_legacy(config, args.dry_run)
    if args.command == "update-history":
        return run_update_history(config, args.force, args.max_count)
    if args.command == "doctor":
        return run_doctor_command(config)
    if args.command == "integrated":
        return run_integrated_command(config, args)
    raise ValueError(f"unsupported command: {args.command}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="co-data-mingpan focused Keno8 CLI")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to YAML config.")
    sub = parser.add_subparsers(dest="command", required=True)
    daily = sub.add_parser("daily", help="Build daily three-line and residual reports.")
    daily.add_argument("--game", default="keno8")
    backtest = sub.add_parser("backtest", help="Backtest unified number sources.")
    backtest.add_argument("--game", default="keno8")
    backtest.add_argument("--window", type=int, default=40)
    charts = sub.add_parser("charts", help="Validate or generate mingpan charts.")
    charts.add_argument("--game", default="keno8")
    charts.add_argument("--mode", choices=("validate", "next", "full"), default="validate")
    charts.add_argument("--limit", type=int, help="Limit full chart generation rows.")
    merge = sub.add_parser("merge", help="Merge full, interim, and next charts into predict data.")
    merge.add_argument("--game", default="keno8")
    merge.add_argument("--limit", type=int, help="Keep latest N historical chart rows.")
    importer = sub.add_parser("import-legacy", help="Copy focused old-repo inputs into this repo.")
    importer.add_argument("--game", default="keno8")
    importer.add_argument("--dry-run", action="store_true", help="Print the copy plan without copying.")
    update = sub.add_parser("update-history", help="Download and strictly merge Keno8 draw history.")
    update.add_argument("--game", default="keno8")
    update.add_argument("--force", action="store_true", help="Replace local history with downloaded rows.")
    update.add_argument("--max-count", type=int, help="Keep latest N rows after merge.")
    doctor = sub.add_parser("doctor", help="Run repository readiness checks.")
    doctor.add_argument("--game", default="keno8")
    integrated = sub.add_parser("integrated", help="Run the focused Keno8 daily pipeline.")
    integrated.add_argument("--game", default="keno8")
    integrated.add_argument("--import-legacy", action="store_true", help="Copy configured legacy inputs first.")
    integrated.add_argument("--update-history", action="store_true", help="Download and merge Keno8 history first.")
    integrated.add_argument("--skip-charts", action="store_true", help="Use existing generated chart files.")
    integrated.add_argument("--full-limit", type=int, help="Limit full chart generation rows.")
    integrated.add_argument("--history-limit", type=int, help="Limit merged prediction history rows.")
    integrated.add_argument("--backtest-window", type=int, default=40)
    return parser


def run_daily(config: object) -> int:
    sources = build_runtime_source_set(config)
    daily = build_daily_report(config, sources)
    daily_paths = write_daily_report(config, daily)
    residual_paths = write_residual_report(config, sources)
    print(f"[OK] daily json: {daily_paths['json']}")
    print(f"[OK] daily md: {daily_paths['md']}")
    print(f"[OK] residual json: {residual_paths['json']}")
    print(f"[OK] residual md: {residual_paths['md']}")
    return 0


def run_backtest(config: object, window: int) -> int:
    sources = build_runtime_source_set(config)
    report = backtest_sources(config, sources, window)
    out = config.paths.reports_dir / "fusion_meta_experiment" / "keno8_source_backtest.json"
    write_json(out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[OK] backtest json: {out}")
    return 0


def run_charts(config: object, mode: str, limit: int | None) -> int:
    if mode == "validate":
        print(json.dumps(validate_chart_inputs(config), ensure_ascii=False, indent=2))
        return 0
    if mode == "next":
        chart = generate_next_chart(config)
        print(json.dumps(chart, ensure_ascii=False, indent=2))
        print(f"[OK] next chart: {config.paths.next_chart}")
        return 0
    if mode == "full":
        rows = generate_full_charts(config, limit=limit)
        print(f"[OK] full charts: {config.paths.generated_charts_full} rows={len(rows)}")
        print(f"[OK] lite charts: {config.paths.generated_charts_lite}")
        return 0
    raise ValueError(f"unsupported chart mode: {mode}")
    return 0


def run_merge(config: object, limit: int | None) -> int:
    summary = merge_configured(config, history_limit=limit)
    print(f"[OK] predict data: {summary.output_path}")
    print(f"[OK] full lite rows: {summary.full_lite_count}")
    print(f"[OK] interim rows: {summary.interim_count}")
    print(f"[OK] merged history rows: {summary.merged_history_count}")
    print(f"[OK] period range: {summary.first_period} -> {summary.last_period}")
    print(f"[OK] target period: {summary.target_period}")
    return 0


def run_import_legacy(config: object, dry_run: bool) -> int:
    items = build_legacy_import_plan(config)
    if dry_run:
        print(format_import_plan(items))
        return 0
    summary = import_legacy_inputs(config)
    for item in summary.copied:
        print(f"[OK] copied {item.label}: {item.target}")
    return 0


def run_update_history(config: object, force: bool, max_count: int | None) -> int:
    summary = update_keno8_history(output_path=config.paths.raw_history, force=force, max_count=max_count)
    print(f"[OK] history json: {summary.output_path}")
    print(f"[OK] downloaded rows: {summary.downloaded_count}")
    print(f"[OK] existing rows: {summary.existing_count}")
    print(f"[OK] merged rows: {summary.merged_count}")
    print(f"[OK] latest period: {summary.latest_period}")
    return 0


def run_doctor_command(config: object) -> int:
    report = run_doctor(config)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def run_integrated_command(config: object, args: argparse.Namespace) -> int:
    summary = run_integrated(
        config,
        PipelineOptions(
            import_legacy=args.import_legacy,
            update_history=args.update_history,
            skip_charts=args.skip_charts,
            full_limit=args.full_limit,
            history_limit=args.history_limit,
            backtest_window=args.backtest_window,
        ),
    )
    if summary.imported:
        print(f"[OK] imported files: {len(summary.imported.copied)}")
    if summary.history_update:
        print(f"[OK] history rows: {summary.history_update.merged_count}")
    if summary.full_chart_count is not None:
        print(f"[OK] full charts rows: {summary.full_chart_count}")
    print(f"[OK] predict data: {summary.merge.output_path}")
    print(f"[OK] daily json: {summary.daily_json}")
    print(f"[OK] residual json: {summary.residual_json}")
    print(f"[OK] backtest json: {summary.backtest_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
