"""Adapter for the legacy mingpan12-data-line fusion report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from co_data_mingpan.data.json_io import read_json
from co_data_mingpan.fusion.three_lines import LineResult


MINGPAN_BASELINE = "ming12_pair"
DATA_BASELINE = "kernel12_data"
FUSION_SELECTED = "pool12_ge5"


@dataclass(frozen=True)
class ArchivedThreeLineReport:
    lines: tuple[LineResult, ...]
    scope: Mapping[str, Any]


def load_archived_three_lines(path: Path | None) -> ArchivedThreeLineReport | None:
    if path is None:
        return None
    if not path.exists():
        raise FileNotFoundError(path)
    report = read_report(path)
    baselines = baselines_by_name(report)
    selected = mapping_value(report, "strict_fusion_selected")
    current = mapping_value(report, "current")
    return ArchivedThreeLineReport(
        lines=(
            LineResult(
                key="mingpan",
                label="命盘线",
                pool12=pool(current, "ming12_pair"),
                metric=metric(baselines[MINGPAN_BASELINE], "val"),
                calibration=metric(baselines[MINGPAN_BASELINE], "cal"),
                method="legacy mingpan pair pool10 compressed to ming12",
                source="archive_three_line",
            ),
            LineResult(
                key="data",
                label="数据线",
                pool12=pool(current, "kernel10"),
                metric=metric(baselines[DATA_BASELINE], "val"),
                calibration=metric(baselines[DATA_BASELINE], "cal"),
                method="legacy neighborhood kernel data line",
                source="archive_three_line",
            ),
            LineResult(
                key="fusion",
                label="融合线",
                pool12=pool(current, FUSION_SELECTED),
                metric=metric(selected[FUSION_SELECTED], "val", "pool12"),
                calibration=metric(selected[FUSION_SELECTED], "cal", "pool12"),
                method="legacy mingpan12 + kernel + main-state strict fusion",
                source="archive_three_line",
                config=mapping_value(selected[FUSION_SELECTED], "config"),
            ),
        ),
        scope={
            "scope": list(report.get("scope", [])),
            "split": dict(mapping_value(report, "split")),
            "data_line": dict(mapping_value(report, "data_line")),
        },
    )


def read_report(path: Path) -> Mapping[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise TypeError(f"three-line archive must be a mapping: {path}")
    return payload


def baselines_by_name(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = report.get("baselines")
    if not isinstance(rows, list):
        raise TypeError("three-line archive baselines must be a list")
    baselines = {str(row["name"]): row for row in rows if isinstance(row, Mapping)}
    missing = [name for name in (MINGPAN_BASELINE, DATA_BASELINE) if name not in baselines]
    if missing:
        raise KeyError(f"missing baseline rows: {missing}")
    return baselines


def pool(current: Mapping[str, Any], key: str) -> tuple[int, ...]:
    values = current.get(key)
    if not isinstance(values, list):
        raise TypeError(f"current.{key} must be a list")
    return tuple(int(value) for value in values[:12])


def metric(row: Mapping[str, Any], split: str, nested: str | None = None) -> Mapping[str, Any]:
    split_row = mapping_value(row, split)
    if nested is None:
        return dict(split_row)
    return dict(mapping_value(split_row, nested))


def mapping_value(row: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = row.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping")
    return value
