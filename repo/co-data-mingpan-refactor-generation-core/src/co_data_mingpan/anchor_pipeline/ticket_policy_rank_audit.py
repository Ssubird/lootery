"""Frozen-archive audit for direct upstream-ranker tickets."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_PERIOD_LIMIT = 18
RANDOM_PICK5_EXPECTED = 1.25
TOP_GROUP_SIZE = 5


def build(
    archive_root: Path,
    actual_by_period: Mapping[str, set[int]],
    period_limit: int = DEFAULT_PERIOD_LIMIT,
) -> dict[str, Any]:
    rows = audit_rows(archive_root, actual_by_period)[-period_limit:]
    if not rows:
        return {
            "n": 0,
            "status": "not_evaluated",
            "reason": "no development-period upstream archives outside the lockbox",
            "direct_rank_enabled": False,
            "production_role": "upstream_feature_source_only",
            "rows": [],
        }
    return {
        "n": len(rows),
        "period_range": [rows[0]["period"], rows[-1]["period"]],
        "top1_avg_hits": average([row["top1_hits"] for row in rows]),
        "top5_ticket_avg_hits": average([row["top5_avg_hits"] for row in rows]),
        "bottom5_ticket_avg_hits": average([row["bottom5_avg_hits"] for row in rows]),
        "avg_score_hit_correlation": average([row["score_hit_correlation"] for row in rows]),
        "random_pick5_expected": RANDOM_PICK5_EXPECTED,
        "direct_rank_enabled": False,
        "production_role": "upstream_feature_source_only",
        "rows": rows,
    }


def audit_rows(archive_root: Path, actual_by_period: Mapping[str, set[int]]) -> list[dict[str, Any]]:
    output = []
    for path in sorted(archive_root.glob("*/live_forecast.json"), key=lambda item: int(item.parent.name)):
        period = path.parent.name
        if period not in actual_by_period:
            continue
        payload = read_json(path)
        if str(payload.get("target_period") or "") != period:
            continue
        top_k = payload.get("top_k") or []
        if len(top_k) < TOP_GROUP_SIZE:
            continue
        output.append(audit_period(period, top_k, actual_by_period[period]))
    return output


def audit_period(period: str, top_k: Sequence[Mapping[str, Any]], actual: set[int]) -> dict[str, Any]:
    hits = [len({int(number) for number in row.get("ticket") or []} & actual) for row in top_k]
    scores = [float(row.get("score") or 0.0) for row in top_k]
    return {
        "period": period,
        "top1_hits": hits[0],
        "top5_avg_hits": average(hits[:TOP_GROUP_SIZE]),
        "bottom5_avg_hits": average(hits[-TOP_GROUP_SIZE:]),
        "best_available_hits": max(hits),
        "score_hit_correlation": round(correlation(scores, hits), 6),
    }


def correlation(left: Sequence[float], right: Sequence[int]) -> float:
    left_avg = statistics.mean(left)
    right_avg = statistics.mean(right)
    numerator = sum((x - left_avg) * (y - right_avg) for x, y in zip(left, right))
    left_var = sum((value - left_avg) ** 2 for value in left)
    right_var = sum((value - right_avg) ** 2 for value in right)
    denominator = math.sqrt(left_var * right_var)
    return numerator / denominator if denominator else 0.0


def average(values: Sequence[float | int]) -> float:
    return round(statistics.mean(values), 6) if values else 0.0


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))
