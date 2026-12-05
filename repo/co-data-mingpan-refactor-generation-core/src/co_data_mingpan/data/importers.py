"""Import the focused legacy inputs into this repository."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from co_data_mingpan.config import AppConfig
from co_data_mingpan.sources.codex_stage2 import CodexStage2Reports


LEGACY_STAGE2_FILES = CodexStage2Reports.REQUIRED_FILES


@dataclass(frozen=True)
class ImportItem:
    label: str
    source: Path
    target: Path


@dataclass(frozen=True)
class ImportSummary:
    copied: tuple[ImportItem, ...]


def build_legacy_import_plan(config: AppConfig) -> tuple[ImportItem, ...]:
    if config.paths.legacy_root is None:
        raise ValueError("paths.legacy_root is required for import-legacy")
    items = [
        ImportItem("raw_history", legacy(config, "dataset/raw/keno8_history.json"), config.paths.raw_history),
        ImportItem("charts_lite", legacy(config, "dataset/full/keno8_charts_lite.json"), config.paths.generated_charts_lite),
        ImportItem("charts_full", legacy(config, "dataset/full/keno8_charts_full.json"), config.paths.generated_charts_full),
        ImportItem("interim_charts", legacy(config, "dataset/interim/keno8_charts.json"), config.paths.interim_charts),
        ImportItem("next_chart", legacy(config, "dataset/predict/keno8_next_chart.json"), config.paths.next_chart),
        ImportItem("archive_daily", legacy(config, "reports/daily_keno8/keno8_daily_prediction_report.json"), required_archive_daily(config)),
        ImportItem("archive_three_line", legacy(config, "reports/fusion_meta_experiment/keno8_mingpan12_data_line_fusion.json"), required_archive_three_line(config)),
    ]
    return (*items, *codex_items(config))


def import_legacy_inputs(config: AppConfig) -> ImportSummary:
    items = build_legacy_import_plan(config)
    missing = [item.source for item in items if not item.source.exists()]
    if missing:
        raise FileNotFoundError(f"missing legacy inputs: {missing}")
    for item in items:
        item.target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item.source, item.target)
    return ImportSummary(copied=items)


def codex_items(config: AppConfig) -> tuple[ImportItem, ...]:
    if config.paths.codex_legacy_reports_dir is None:
        raise ValueError("paths.codex_legacy_reports_dir is required for import-legacy")
    return tuple(
        ImportItem(f"codex_stage2:{name}", config.paths.codex_legacy_reports_dir / name, config.paths.codex_stage2_reports_dir / name)
        for name in LEGACY_STAGE2_FILES
    )


def legacy(config: AppConfig, relative: str) -> Path:
    if config.paths.legacy_root is None:
        raise ValueError("paths.legacy_root is required for import-legacy")
    return config.paths.legacy_root / Path(relative)


def required_archive_daily(config: AppConfig) -> Path:
    if config.paths.archive_daily_report is None:
        raise ValueError("paths.archive_daily_report is required for import-legacy")
    return config.paths.archive_daily_report


def required_archive_three_line(config: AppConfig) -> Path:
    if config.paths.archive_three_line_report is None:
        raise ValueError("paths.archive_three_line_report is required for import-legacy")
    return config.paths.archive_three_line_report


def format_import_plan(items: Iterable[ImportItem]) -> str:
    rows = ["legacy import plan:"]
    rows.extend(f"- {item.label}: {item.source} -> {item.target}" for item in items)
    return "\n".join(rows)
