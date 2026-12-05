"""Feature building for anchor-first experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from co_data_mingpan.anchor_pipeline.anchor_selector_policies import line_sets

NUMBER_MIN = 1
NUMBER_MAX = 80

LINE_FEATURES = {
    "fusion_pick": ("fusion_pick_exact", "fusion_pick_nei", 3.0),
    "fusion_pool": ("fusion_pool_exact", "fusion_pool_nei", 1.1),
    "mingpan_pick": ("mingpan_pick_exact", "mingpan_pick_nei", 2.4),
    "mingpan_pool": ("mingpan_pool_exact", "mingpan_pool_nei", 0.8),
    "data_pick": ("data_pick_exact", "data_pick_nei", 1.6),
    "data_pool": ("data_pool_exact", "data_pool_nei", 0.5),
    "residual_pick": ("residual_pick_exact", "residual_pick_nei", 2.0),
    "residual_pool": ("residual_pool_exact", "residual_pool_nei", 0.7),
}

HISTORY_FEATURES = (
    "prev_exact",
    "prev_band",
    "freq_exact_5",
    "freq_exact_10",
    "freq_band_5",
    "freq_band_10",
    "freq_band_20",
    "cold50",
    "band_cold50",
    "cold50_top5",
    "band_gap",
    "zone_low",
    "zone_mid",
    "zone_high",
)

FEATURE_KEYS = tuple(
    key for pair in LINE_FEATURES.values() for key in (pair[0], pair[1])
) + ("line_agree_exact", "line_agree_nei", *HISTORY_FEATURES)


@dataclass(frozen=True)
class AnchorRow:
    period: str
    date: str
    source: str
    features: Mapping[int, Mapping[str, float]]
    labels: Mapping[int, Sequence[str]]
    line_order: Mapping[str, Sequence[int]]
    actual: frozenset[int] | None


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_daily_reports(archive_root: Path, latest_daily: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    reports: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}
    for path in archive_root.glob("*/daily_prediction_report.json"):
        payload = read_json(path)
        period = str((payload.get("target") or {}).get("period") or path.parent.name)
        reports[period] = payload
        sources[period] = str(path)
    if latest_daily.exists():
        payload = read_json(latest_daily)
        period = str((payload.get("target") or {}).get("period") or "")
        if period:
            reports[period] = payload
            sources[period] = str(latest_daily)
    if not reports:
        raise ValueError(f"no daily reports found under {archive_root}")
    return reports, sources


def select_settled_periods(
    daily_by_period: Mapping[str, Any],
    actual_by_period: Mapping[str, set[int]],
    target_count: int,
) -> list[str]:
    periods = sorted([period for period in daily_by_period if period in actual_by_period], key=int)
    if target_count > 0:
        periods = periods[-target_count:]
    if not periods:
        raise ValueError("no settled daily reports available for anchor-first evaluation")
    return periods


def latest_daily_period(latest_daily: Path, daily_by_period: Mapping[str, Any]) -> str:
    if latest_daily.exists():
        payload = read_json(latest_daily)
        period = str((payload.get("target") or {}).get("period") or "")
        if period in daily_by_period:
            return period
    return sorted(daily_by_period, key=int)[-1]


def actual_history(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, frozenset[int], str]]:
    history = []
    for row in rows:
        numbers = row.get("numbers") or []
        if numbers:
            history.append((str(row["period"]), frozenset(int(number) for number in numbers), str(row.get("date") or "")))
    return history


def build_anchor_row(
    period: str,
    daily: Mapping[str, Any],
    history: Sequence[tuple[str, frozenset[int], str]],
    actual: set[int] | None,
    source: str,
) -> AnchorRow:
    features = empty_features()
    labels = {number: [] for number in number_range()}
    add_daily_features(features, labels, daily)
    add_history_features(features, labels, history, period)
    return AnchorRow(
        period=period,
        date=str((daily.get("target") or {}).get("date") or ""),
        source=source,
        features=freeze_features(features),
        labels={number: tuple(values) for number, values in labels.items()},
        line_order=extract_line_order(daily),
        actual=frozenset(actual) if actual else None,
    )


def empty_features() -> dict[int, dict[str, float]]:
    return {number: {key: 0.0 for key in FEATURE_KEYS} for number in number_range()}


def extract_line_order(daily: Mapping[str, Any]) -> dict[str, list[int]]:
    output: dict[str, list[int]] = {}
    for line in daily.get("three_lines") or []:
        key = str(line.get("key") or "")
        output[f"{key}_pick"] = [int(number) for number in line.get("pick5") or []]
        output[f"{key}_pool"] = [int(number) for number in line.get("pool12") or []]
    for line in daily.get("experiment_lines") or []:
        if line.get("source") == "residual_attention":
            ticket = line.get("ticket") or {}
            output["residual_pick"] = [int(number) for number in ticket.get("pick5") or []]
            output["residual_pool"] = [int(number) for number in ticket.get("pool12") or []]
    return output


def add_daily_features(
    features: dict[int, dict[str, float]],
    labels: dict[int, list[str]],
    daily: Mapping[str, Any],
) -> None:
    sets = line_sets(daily)
    for source_key, (exact_key, neighbor_key, weight) in LINE_FEATURES.items():
        for number in sets.get(source_key, set()):
            add_anchor_feature(features, labels, number, exact_key, neighbor_key, weight, source_key)
            add_agreement(features, number, weight)


def add_anchor_feature(
    features: dict[int, dict[str, float]],
    labels: dict[int, list[str]],
    number: int,
    exact_key: str,
    neighbor_key: str,
    weight: float,
    label: str,
) -> None:
    if inside(number):
        features[number][exact_key] += weight
        labels[number].append(f"{label}:exact")
    for candidate in (number - 1, number + 1):
        if inside(candidate):
            features[candidate][neighbor_key] += weight
            labels[candidate].append(f"{label}:neighbor")


def add_agreement(features: dict[int, dict[str, float]], number: int, weight: float) -> None:
    if inside(number):
        features[number]["line_agree_exact"] += 1.0
    for candidate in (number - 1, number + 1):
        if inside(candidate):
            features[candidate]["line_agree_nei"] += weight / 3.0


def add_history_features(
    features: dict[int, dict[str, float]],
    labels: dict[int, list[str]],
    history: Sequence[tuple[str, frozenset[int], str]],
    period: str,
) -> None:
    past = [numbers for prior, numbers, _ in history if int(prior) < int(period)]
    previous = past[-1] if past else frozenset()
    exact50 = exact_counts(past[-50:])
    band50 = {number: band_count(number, past[-50:]) for number in number_range()}
    for number in number_range():
        band = set(anchor_band(number))
        features[number]["prev_exact"] = 1.0 if number in previous else 0.0
        features[number]["prev_band"] = 1.0 if band & previous else 0.0
        features[number]["freq_exact_5"] = exact_frequency(number, past[-5:])
        features[number]["freq_exact_10"] = exact_frequency(number, past[-10:])
        features[number]["freq_band_5"] = band_count(number, past[-5:])
        features[number]["freq_band_10"] = band_count(number, past[-10:])
        features[number]["freq_band_20"] = band_count(number, past[-20:])
        features[number]["cold50"] = 1.0 / (1.0 + exact50.get(number, 0))
        features[number]["band_cold50"] = 1.0 / (1.0 + band50[number])
        features[number]["band_gap"] = min(periods_since_band_hit(number, past), 30) / 30.0
        add_zone_features(features[number], number)
    for number in cold_numbers(exact50):
        features[number]["cold50_top5"] = 1.0
        labels[number].append("cold50_top5")


def exact_counts(rows: Sequence[frozenset[int]]) -> dict[int, int]:
    counts = {number: 0 for number in number_range()}
    for row in rows:
        for number in row:
            counts[int(number)] += 1
    return counts


def exact_frequency(number: int, rows: Sequence[frozenset[int]]) -> float:
    return float(sum(1 for row in rows if number in row))


def band_count(number: int, rows: Sequence[frozenset[int]]) -> float:
    band = set(anchor_band(number))
    return float(sum(1 for row in rows if band & row))


def periods_since_band_hit(number: int, rows: Sequence[frozenset[int]]) -> int:
    band = set(anchor_band(number))
    for offset, row in enumerate(reversed(rows), start=1):
        if band & row:
            return offset
    return len(rows) + 1


def add_zone_features(features: dict[str, float], number: int) -> None:
    features["zone_low"] = 1.0 if number <= 26 else 0.0
    features["zone_mid"] = 1.0 if 27 <= number <= 53 else 0.0
    features["zone_high"] = 1.0 if number >= 54 else 0.0


def cold_numbers(exact50: Mapping[int, int]) -> list[int]:
    return [number for number, _ in sorted(exact50.items(), key=lambda item: (item[1], item[0]))[:5]]


def freeze_features(features: Mapping[int, Mapping[str, float]]) -> dict[int, dict[str, float]]:
    return {number: dict(values) for number, values in features.items()}


def anchor_success(anchor: int, actual: frozenset[int]) -> bool:
    return bool(set(anchor_band(anchor)) & set(actual))


def anchor_band(anchor: int) -> list[int]:
    return [number for number in (int(anchor) - 1, int(anchor), int(anchor) + 1) if inside(number)]


def number_range() -> range:
    return range(NUMBER_MIN, NUMBER_MAX + 1)


def inside(number: int) -> bool:
    return NUMBER_MIN <= int(number) <= NUMBER_MAX


def copy_text(values: Sequence[int]) -> str:
    return "-".join(f"{int(number):02d}" for number in values)
