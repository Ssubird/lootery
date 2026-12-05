"""Immutable runtime contracts for the source-anchor pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from co_data_mingpan.anchor_pipeline import base_model_versions
from co_data_mingpan.anchor_pipeline import root_anchor_services
from co_data_mingpan.anchor_pipeline.anchor_backbone import AnchorContext


@dataclass(frozen=True)
class Config:
    history_path: Path
    archive_root: Path
    experiments_dir: Path
    output_dir: Path
    target_count: int
    lag_periods: tuple[int, ...]
    topk_size: int
    max_main: int
    max_exploration: int
    max_shared_numbers: int
    classifier_seed: int
    max_pairs_per_period: int
    publish_fixed: bool
    reuse_published: bool
    reuse_report: Path


@dataclass(frozen=True)
class Context:
    config: Config
    history: list[dict[str, Any]]
    actual_by_period: dict[str, set[int]]
    versions: list[base_model_versions.BaseVersion]
    period_order: tuple[str, ...]
    anchors: AnchorContext
    services: root_anchor_services.RootAnchorServices = field(
        default_factory=root_anchor_services.RootAnchorServices.production
    )


@dataclass(frozen=True)
class TrainedVariant:
    version: base_model_versions.BaseVersion
    variant: str
    rows: list[dict[str, Any]]
    events: dict[str, list[int]]
    residual_memory: dict[str, Any]
    classifier: Any
    training_pairs: int
    training_seconds: float
    dropped_periods: int


@dataclass(frozen=True)
class TargetRun:
    target: str
    requested_lag: int
    daily: Mapping[str, Any]
    trained: TrainedVariant
