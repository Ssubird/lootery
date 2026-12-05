"""Configuration loading for repository paths and pipeline options."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Mapping

import yaml


DEFAULT_CONFIG = Path("config") / "keno8.yaml"


@dataclass(frozen=True)
class PathConfig:
    raw_history: Path
    predict_data: Path
    charts_lite: Path
    charts_full: Path
    interim_charts: Path
    reports_dir: Path
    codex_stage2_reports_dir: Path
    archive_daily_report: Path | None
    archive_daily_history_dir: Path | None
    archive_three_line_report: Path | None
    next_chart: Path
    generated_charts_full: Path
    generated_charts_lite: Path
    iztro_root: Path
    legacy_root: Path | None
    codex_legacy_reports_dir: Path | None


@dataclass(frozen=True)
class FeatureConfig:
    enabled_sources: tuple[str, ...]


@dataclass(frozen=True)
class FusionConfig:
    validation_window: int
    selection_window: int


@dataclass(frozen=True)
class ThreeLineConfig:
    mode: str
    archive_role: str


@dataclass(frozen=True)
class LockboxConfig:
    size: int
    audit_log: Path


@dataclass(frozen=True)
class CalibrationGateConfig:
    holdout_size: int
    ece_threshold: float
    relative_limit: float
    bins: int


@dataclass(frozen=True)
class EvaluationConfig:
    lockbox: LockboxConfig
    calibration: CalibrationGateConfig


@dataclass(frozen=True)
class MingpanConfig:
    time_index: int
    gender: str
    calendar: str
    language: str
    astro_type: str


@dataclass(frozen=True)
class AppConfig:
    root: Path
    paths: PathConfig
    features: FeatureConfig
    fusion: FusionConfig
    three_lines: ThreeLineConfig
    evaluation: EvaluationConfig
    mingpan: MingpanConfig


def load_config(path: Path | str = DEFAULT_CONFIG) -> AppConfig:
    config_path = Path(path)
    root = config_path.resolve().parents[1] if config_path.parent.name == "config" else Path.cwd()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return AppConfig(
        root=root,
        paths=parse_paths(root, mapping(raw, "paths")),
        features=parse_features(mapping(raw, "features")),
        fusion=parse_fusion(mapping(raw, "fusion")),
        three_lines=parse_three_lines(mapping(raw, "three_lines")),
        evaluation=parse_evaluation(root, mapping(raw, "evaluation")),
        mingpan=parse_mingpan(mapping(raw, "mingpan")),
    )


def parse_paths(root: Path, raw: Mapping[str, Any]) -> PathConfig:
    return PathConfig(
        raw_history=resolve(root, required(raw, "raw_history")),
        predict_data=resolve(root, required(raw, "predict_data")),
        charts_lite=resolve(root, required(raw, "charts_lite")),
        charts_full=resolve(root, required(raw, "charts_full")),
        interim_charts=resolve(root, str(raw.get("interim_charts", "data/interim/keno8_charts.json"))),
        reports_dir=resolve(root, required(raw, "reports_dir")),
        codex_stage2_reports_dir=resolve(root, required(raw, "codex_stage2_reports_dir")),
        archive_daily_report=optional_path(root, raw.get("archive_daily_report")),
        archive_daily_history_dir=optional_path(root, raw.get("archive_daily_history_dir")),
        archive_three_line_report=optional_path(root, raw.get("archive_three_line_report")),
        next_chart=resolve(root, str(raw.get("next_chart", "data/predict/keno8_next_chart.json"))),
        generated_charts_full=resolve(root, str(raw.get("generated_charts_full", "data/full/keno8_charts_full.json"))),
        generated_charts_lite=resolve(root, str(raw.get("generated_charts_lite", "data/full/keno8_charts_lite.json"))),
        iztro_root=resolve(root, str(raw.get("iztro_root", "vendor/iztro"))),
        legacy_root=optional_path(root, raw.get("legacy_root")),
        codex_legacy_reports_dir=optional_path(root, raw.get("codex_legacy_reports_dir")),
    )


def parse_features(raw: Mapping[str, Any]) -> FeatureConfig:
    sources = raw.get("enabled_sources", ())
    if not isinstance(sources, list):
        raise TypeError("features.enabled_sources must be a list")
    return FeatureConfig(enabled_sources=tuple(str(source) for source in sources))


def parse_fusion(raw: Mapping[str, Any]) -> FusionConfig:
    return FusionConfig(
        validation_window=int(raw.get("validation_window", 40)),
        selection_window=int(raw.get("selection_window", 16)),
    )


def parse_three_lines(raw: Mapping[str, Any]) -> ThreeLineConfig:
    mode = str(raw.get("mode", "archive"))
    if mode not in {"native", "archive"}:
        raise ValueError("three_lines.mode must be 'native' or 'archive'")
    role = str(mapping(raw, "archive").get("role", "comparison_only"))
    if role not in {"comparison_only", "production"}:
        raise ValueError("three_lines.archive.role must be 'comparison_only' or 'production'")
    return ThreeLineConfig(mode=mode, archive_role=role)


def parse_evaluation(root: Path, raw: Mapping[str, Any]) -> EvaluationConfig:
    lockbox_raw = mapping(raw, "lockbox")
    calibration_raw = mapping(raw, "calibration") if "calibration" in raw else {}
    return EvaluationConfig(
        lockbox=LockboxConfig(
            size=int(lockbox_raw.get("size", 120)),
            audit_log=resolve(root, str(lockbox_raw.get("audit_log", "logs/lockbox_audit.jsonl"))),
        ),
        calibration=CalibrationGateConfig(
            holdout_size=int(calibration_raw.get("holdout_size", 60)),
            ece_threshold=float(calibration_raw.get("ece_threshold", 0.05)),
            relative_limit=float(calibration_raw.get("relative_limit", 1.20)),
            bins=int(calibration_raw.get("bins", 10)),
        ),
    )


def parse_mingpan(raw: Mapping[str, Any]) -> MingpanConfig:
    return MingpanConfig(
        time_index=int(raw.get("time_index", 11)),
        gender=str(raw.get("gender", "male")),
        calendar=str(raw.get("calendar", "solar")),
        language=str(raw.get("language", "zh-CN")),
        astro_type=str(raw.get("astro_type", "heaven")),
    )


def mapping(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping")
    return value


def required(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if not value:
        raise ValueError(f"missing config path: {key}")
    return str(value)


def optional_path(root: Path, value: Any) -> Path | None:
    if not value:
        return None
    return resolve(root, str(value))


def resolve(root: Path, value: str) -> Path:
    path = Path(expand_path_value(value))
    return path if path.is_absolute() else root / path


def expand_path_value(value: str) -> str:
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", _expand_match, str(value))


def _expand_match(match: re.Match[str]) -> str:
    name = match.group(1)
    fallback = match.group(2)
    value = os.environ.get(name)
    if value is not None and value != "":
        return value
    if fallback is not None:
        return fallback
    raise ValueError(f"environment variable {name} is required by config path")
