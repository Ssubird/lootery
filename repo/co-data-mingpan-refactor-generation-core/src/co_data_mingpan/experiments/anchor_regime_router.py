"""Prequential router for focused-anchor strategies.

The router may use only outcomes strictly earlier than the period it selects for.
It evaluates several declared lookback windows without promoting a winner.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

STRATEGIES = (
    "stage187_static_spread",
    "stage188_mainline_static_spread",
    "focused_static_spread",
    "focused_logit_spread",
    "focused_forest_spread",
    "focused_blend_spread",
)
LOOKBACKS = (4, 6, 8)
DEFAULT_FOCUSED_ANCHOR = Path("reports/focused_anchor_model/focused_anchor_model.json")


@dataclass(frozen=True)
class RouteConfig:
    count: int = 2
    warmup: int = 4


def run(path: Path = DEFAULT_FOCUSED_ANCHOR, config: RouteConfig = RouteConfig()) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = aligned_rows(payload, config.count)
    baseline = summarize(rows["stage187_static_spread"][config.warmup :])
    routes = {
        str(lookback): route(rows, lookback=lookback, warmup=config.warmup)
        for lookback in LOOKBACKS
    }
    return {
        "source": str(path),
        "count": config.count,
        "common_periods": len(next(iter(rows.values()))),
        "warmup": config.warmup,
        "baseline": baseline,
        "routes": routes,
        "verdict": robust_verdict(baseline, routes),
    }


def aligned_rows(payload: Mapping[str, Any], count: int) -> dict[str, list[dict[str, Any]]]:
    key = f"top{count}"
    by_strategy: dict[str, dict[str, dict[str, Any]]] = {}
    for name in STRATEGIES:
        recent = payload["strategies"][name][key]["recent_rows"]
        by_strategy[name] = {str(row["period"]): dict(row) for row in recent}
    common = set.intersection(*(set(rows) for rows in by_strategy.values()))
    periods = sorted(common, key=int)
    if len(periods) < 8:
        raise ValueError(f"anchor regime routing needs at least 8 common periods, got {len(periods)}")
    return {name: [rows[period] for period in periods] for name, rows in by_strategy.items()}


def route(rows: Mapping[str, Sequence[Mapping[str, Any]]], *, lookback: int, warmup: int) -> dict[str, Any]:
    selected: list[dict[str, Any]] = []
    total = len(next(iter(rows.values())))
    for index in range(warmup, total):
        history_start = max(0, index - lookback)
        winner = max(
            STRATEGIES,
            key=lambda name: policy_score(rows[name][history_start:index], name),
        )
        selected.append({"strategy": winner, **dict(rows[winner][index])})
    summary = summarize(selected)
    summary["lookback"] = lookback
    summary["selected_counts"] = frequency(row["strategy"] for row in selected)
    summary["rows"] = compact_rows(selected)
    return summary


def policy_score(rows: Sequence[Mapping[str, Any]], name: str) -> tuple[float, float, int]:
    anchor = sum(int(row["anchor_hits"]) for row in rows) / len(rows)
    band = sum(int(row["band_hits"]) for row in rows) / len(rows)
    return anchor, band, -STRATEGIES.index(name)


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    anchor = [int(row["anchor_hits"]) for row in rows]
    band = [int(row["band_hits"]) for row in rows]
    return {
        "periods": len(rows),
        "avg_anchor_hits": round(sum(anchor) / len(anchor), 6),
        "avg_band_hits": round(sum(band) / len(band), 6),
        "zero_anchor": sum(value == 0 for value in anchor),
        "all_anchor_success": sum(value >= 2 for value in anchor),
    }


def frequency(values: Sequence[str] | Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def compact_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "period": row["period"],
            "strategy": row["strategy"],
            "anchor_hits": row["anchor_hits"],
            "band_hits": row["band_hits"],
            "anchors": [item["number"] for item in row["anchors"]],
        }
        for row in rows
    ]


def robust_verdict(baseline: Mapping[str, Any], routes: Mapping[str, Mapping[str, Any]]) -> str:
    improvements = [
        float(row["avg_anchor_hits"]) > float(baseline["avg_anchor_hits"])
        and float(row["avg_band_hits"]) >= float(baseline["avg_band_hits"])
        for row in routes.values()
    ]
    return "candidate" if all(improvements) else "reject"
