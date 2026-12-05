"""Immutable inputs for the anchor-objective research pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class Config:
    predict_path: Path
    archive_root: Path
    latest_daily: Path
    latest_upstream_decision: Path
    output_dir: Path
    target_count: int
    top_limit: int
    ml_min_train: int


@dataclass(frozen=True)
class Decision:
    period: str
    source: str
    payload: Mapping[str, Any]
