"""Focused DBSCAN negative-pool provider used by the production mainline."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HISTORY_PATH = ROOT / "data" / "raw" / "keno8_history.json"
DEFAULT_GATE_REPORT = ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json"
GATE_SIZE = 6
PROTECTED_PREFIX = 10

NEGATIVE_GATE_STATS: dict[str, Any] = {
    "name": "dbscan_hot_exclude6_p10",
    "n_periods": 120,
    "size": GATE_SIZE,
    "observed_avg_hits": 1.292,
    "random_expected_hits": 1.5,
    "z_vs_random": -2.223,
    "p_one_sided": 0.0131,
    "delta_avg": -0.208,
    "verdict": "negative_gate_significant_120p_holdout",
    "source": "experiments/stage72_exclusion_rerank_architecture (120-period holdout)",
    "explanation": (
        "DBSCAN ranks six hot cluster numbers outside the protected top10. "
        "Their 120-period holdout average was 1.292 versus random 1.5."
    ),
}

_LOCK = threading.Lock()
_CONTEXT_CACHE: dict[
    str,
    tuple[tuple[int, int], tuple[int, int], tuple[Any, Mapping[str, Any], Any]],
] = {}


def blocked_map(
    periods: Sequence[str],
    *,
    history_path: Path = DEFAULT_HISTORY_PATH,
    gate_report: Path = DEFAULT_GATE_REPORT,
) -> dict[str, tuple[int, ...]]:
    history_rows, records, cache = _ensure_context(history_path, gate_report)
    del history_rows
    output: dict[str, tuple[int, ...]] = {}
    for period in periods:
        record = records.get(str(period))
        if record is None:
            continue
        index = cache.history_index(str(period))
        output[str(period)] = _negative_pool(record, cache, index)
    return output


def compute_from_live(
    live_forecast_path: Path,
    *,
    history_path: Path = DEFAULT_HISTORY_PATH,
    gate_report: Path = DEFAULT_GATE_REPORT,
) -> tuple[str, tuple[int, ...]]:
    from co_data_mingpan.negative_pool_core import source_enrichment as stage71

    history_rows, _, cache = _ensure_context(history_path, gate_report)
    live = json.loads(live_forecast_path.read_text(encoding="utf-8"))
    normalized = _normalize_live_forecast(live, live_forecast_path)
    record = stage71._forward_record(normalized, history_rows)
    index = _live_history_index(str(record.period), cache, len(history_rows))
    return str(record.period), _negative_pool(record, cache, index)


def _normalize_live_forecast(live: object, path: Path) -> dict[str, Any]:
    if not isinstance(live, Mapping):
        raise TypeError(f"live forecast must be an object: {path}")
    period = str(live.get("target_period") or live.get("period") or "")
    if not period.isdigit():
        raise ValueError(f"live forecast has no numeric period: {path}")
    return {**live, "period": period}


def actual_for_period(history_path: Path, period: str) -> tuple[int, ...] | None:
    from co_data_mingpan.negative_pool_core import records as stage61

    for row in stage61._load_history_rows(history_path):
        if str(row.period) == str(period):
            return tuple(sorted(int(number) for number in row.numbers))
    return None


def _ensure_context(history_path: Path, gate_report: Path) -> tuple[Any, Mapping[str, Any], Any]:
    from co_data_mingpan.negative_pool_core import records as stage61
    from co_data_mingpan.negative_pool_core.organic_features import OrganicCache

    if not gate_report.exists():
        raise FileNotFoundError(f"dbscan gate needs a stage39 report at {gate_report}")
    key = f"{history_path.resolve()}|{gate_report.resolve()}"
    with _LOCK:
        history_signature = _file_signature(history_path)
        gate_signature = _file_signature(gate_report)
        cached = _CONTEXT_CACHE.get(key)
        if cached is not None and cached[:2] == (history_signature, gate_signature):
            return cached[2]
        history_rows = stage61._load_history_rows(history_path)
        records = stage61._load_records(gate_report, history_rows)
        cache = OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
        value = history_rows, {record.period: record for record in records}, cache
        _CONTEXT_CACHE[key] = history_signature, gate_signature, value
        return value


def _file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _negative_pool(record: Any, cache: Any, index: int) -> tuple[int, ...]:
    from co_data_mingpan.negative_pool_core import exclusion as stage72

    maps = cache.features(index=index, row=record)
    ranking = stage72._rank_feature(record, maps["dbscan_hot"], reverse=True)
    return tuple(
        int(number)
        for number in stage72._negative_pool_from_rank(
            record,
            ranking,
            size=GATE_SIZE,
            protected_prefix=PROTECTED_PREFIX,
        )
    )


def _live_history_index(period: str, cache: Any, history_count: int) -> int:
    if period in cache.period_to_index:
        return int(cache.history_index(period))
    return int(history_count)
