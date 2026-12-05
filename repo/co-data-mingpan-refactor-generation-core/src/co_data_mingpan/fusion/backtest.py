"""Backtest entry points."""

from __future__ import annotations

from typing import Any

from co_data_mingpan.config import AppConfig
from co_data_mingpan.fusion.archive_three_line import load_archived_three_lines
from co_data_mingpan.fusion.metrics import ticket_metric
from co_data_mingpan.fusion.three_lines import LineResult
from co_data_mingpan.sources.source_set import SourceSet


def backtest_sources(config: AppConfig, sources: SourceSet, window: int) -> dict[str, Any]:
    grouped: dict[str, dict[str, tuple[int, ...]]] = {}
    actual: dict[str, frozenset[int]] = {}
    for source in sources.historical:
        if not source.actual_numbers:
            continue
        grouped.setdefault(source.name, {})[source.period] = source.top(12)
        actual[source.period] = source.actual_numbers
    recent_actual = recent_periods(actual, window)
    rows = {
        "window": window,
        "source_count": len(grouped),
        "sources": {
            name: ticket_metric(filter_periods(tickets, recent_actual), recent_actual)
            for name, tickets in sorted(grouped.items())
        },
    }
    archive_path = config.paths.archive_three_line_report
    if config.three_lines.mode == "native" and (
        archive_path is None or not archive_path.exists()
    ):
        archived = None
    else:
        archived = load_archived_three_lines(archive_path)
    if archived:
        rows["sources"].update(archive_metrics(archived.lines))
        rows["source_count"] = len(rows["sources"])
    return rows


def recent_periods(actual: dict[str, frozenset[int]], window: int) -> dict[str, frozenset[int]]:
    periods = sorted(actual, key=int)[-window:]
    return {period: actual[period] for period in periods}


def filter_periods(tickets: dict[str, tuple[int, ...]], actual: dict[str, frozenset[int]]) -> dict[str, tuple[int, ...]]:
    return {period: ticket for period, ticket in tickets.items() if period in actual}


def archive_metrics(lines: tuple[LineResult, ...]) -> dict[str, dict[str, object]]:
    return {
        f"archive_{line.key}_line": dict(line.metric)
        for line in lines
    }
