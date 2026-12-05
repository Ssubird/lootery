"""Adapters for archived legacy daily Keno8 expert lines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.data.json_io import read_json
from co_data_mingpan.number_utils import unique_numbers
from co_data_mingpan.sources.models import NumberSource


DAILY_HISTORY_PATTERN = "keno8_daily_prediction_*.json"
PRIMARY_PREFIX = "legacy_daily_"
EXPERIMENT_PREFIX = "legacy_exp_"
CONSENSUS_SOURCE = "legacy_expert_consensus"
CONSENSUS_TOP_LIMIT = 12
RANK_BASE = 18.0
MIN_METRIC_AVG = 0.1


@dataclass(frozen=True)
class LegacyDailyBundle:
    current: tuple[NumberSource, ...]
    historical: tuple[NumberSource, ...]
    diagnostics: tuple[str, ...] = ()


def load_legacy_daily_bundle(
    *,
    current_path: Path | None,
    history_dir: Path | None,
    target_period: str,
) -> LegacyDailyBundle:
    historical, history_diagnostics = historical_sources(history_dir)
    current, current_diagnostics = current_sources(current_path, target_period)
    consensus = consensus_source(current, target_period)
    current_rows = (*current, consensus) if consensus else current
    return LegacyDailyBundle(
        current=tuple(current_rows),
        historical=tuple(historical),
        diagnostics=(*history_diagnostics, *current_diagnostics),
    )


def historical_sources(history_dir: Path | None) -> tuple[list[NumberSource], tuple[str, ...]]:
    if history_dir is None:
        return [], ("archive_daily_history_dir is not configured",)
    if not history_dir.exists():
        return [], (f"archive daily history dir missing: {history_dir}",)
    rows: list[NumberSource] = []
    for path in sorted(history_dir.glob(DAILY_HISTORY_PATTERN)):
        report = read_report(path)
        report_sources = sources_from_report(report, require_current_target=False)
        rows.extend(report_sources)
        consensus = consensus_source(report_sources, report_period(report))
        if consensus:
            rows.append(consensus)
    return rows, ()


def current_sources(current_path: Path | None, target_period: str) -> tuple[tuple[NumberSource, ...], tuple[str, ...]]:
    if current_path is None:
        return (), ("archive_daily_report is not configured",)
    if not current_path.exists():
        return (), (f"archive daily report missing: {current_path}",)
    report = read_report(current_path)
    period = report_period(report)
    if period != str(target_period):
        return (), (f"archive daily report is stale for target {target_period}: target.period={period}",)
    return tuple(sources_from_report(report, require_current_target=True)), ()


def sources_from_report(report: Mapping[str, Any], *, require_current_target: bool) -> list[NumberSource]:
    period = report_period(report)
    rows = [*primary_line_sources(report, period), *experiment_line_sources(report, period)]
    if require_current_target and not rows:
        raise ValueError(f"legacy daily report has no usable sources for {period}")
    return rows


def primary_line_sources(report: Mapping[str, Any], period: str) -> list[NumberSource]:
    rows = report.get("three_lines", [])
    if not isinstance(rows, list):
        raise TypeError("legacy daily three_lines must be a list")
    sources = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        name = f"{PRIMARY_PREFIX}{row.get('key')}"
        sources.append(source_from_row(name, period, row.get("pool12"), row.get("validation"), row))
    return [source for source in sources if source is not None]


def experiment_line_sources(report: Mapping[str, Any], period: str) -> list[NumberSource]:
    rows = report.get("experiment_lines", [])
    if not isinstance(rows, list):
        raise TypeError("legacy daily experiment_lines must be a list")
    sources = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        ticket = row.get("ticket")
        if not isinstance(ticket, Mapping):
            continue
        pool12 = ticket.get("pool12")
        if not pool12:
            continue
        name = f"{EXPERIMENT_PREFIX}{row.get('source')}_{row.get('type')}"
        sources.append(source_from_row(name, period, pool12, row.get("pool12_metric"), row))
    return [source for source in sources if source is not None]


def source_from_row(
    name: str,
    period: str,
    numbers: Any,
    metric: Any,
    raw: Mapping[str, Any],
) -> NumberSource | None:
    ranked = unique_numbers(numbers or ())
    if len(ranked) < CONSENSUS_TOP_LIMIT:
        return None
    return NumberSource.create(
        name=clean_name(name),
        family="legacy_daily",
        period=period,
        ranked_numbers=ranked,
        metadata={
            "metric": dict(metric) if isinstance(metric, Mapping) else {},
            "label": str(raw.get("label", "")),
            "usage": str(raw.get("usage", "")),
        },
    )


def consensus_source(sources: Sequence[NumberSource], period: str) -> NumberSource | None:
    eligible = [source for source in sources if source.metadata]
    if not eligible:
        return None
    scores = consensus_scores(eligible)
    ranked = tuple(number for number, _score in sorted(scores.items(), key=lambda item: (-item[1], item[0])))
    return NumberSource.create(
        name=CONSENSUS_SOURCE,
        family="legacy_daily",
        period=period,
        ranked_numbers=ranked,
        metadata={
            "source_count": len(eligible),
            "source_names": [source.name for source in eligible],
            "method": "rank-weighted vote using archived validation avg/ge5/ge4",
        },
    )


def consensus_scores(sources: Sequence[NumberSource]) -> dict[int, float]:
    scores: dict[int, float] = {}
    for source in sources:
        weight = metric_weight(metric_from(source))
        if weight <= 0:
            continue
        for rank, number in enumerate(source.top(CONSENSUS_TOP_LIMIT), start=1):
            scores[number] = scores.get(number, 0.0) + weight * max(1.0, RANK_BASE - rank)
    return scores


def metric_from(source: NumberSource) -> Mapping[str, Any]:
    metadata = source.metadata or {}
    metric = metadata.get("metric", {})
    return metric if isinstance(metric, Mapping) else {}


def metric_weight(metric: Mapping[str, Any]) -> float:
    avg = float(metric.get("avg", 0.0) or 0.0)
    if avg <= MIN_METRIC_AVG:
        return 1.0
    ge5 = float(metric.get("ge5", 0.0) or 0.0)
    ge4 = float(metric.get("ge4", 0.0) or 0.0)
    n = max(float(metric.get("n", 0.0) or 0.0), 1.0)
    return avg + ge5 / n + 0.5 * ge4 / n


def report_period(report: Mapping[str, Any]) -> str:
    target = report.get("target")
    if not isinstance(target, Mapping) or not target.get("period"):
        raise ValueError("legacy daily report target.period is required")
    return str(target["period"])


def read_report(path: Path) -> Mapping[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise TypeError(f"legacy daily report must be a mapping: {path}")
    return payload


def clean_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(value))
    return "_".join(part for part in cleaned.split("_") if part)
