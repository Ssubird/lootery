"""Policy experiments for anchor selector research."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

RECENT_WINDOW = 12
PORTFOLIO_SIZE = 5
MAX_DIVERSE_OVERLAP = 2

Decision = Mapping[str, Any]
Ticket = tuple[int, ...]


def load_daily_reports(archive_root: Path, latest_daily: Path) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for path in archive_root.glob("*/daily_prediction_report.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        period = str((payload.get("target") or {}).get("period") or path.parent.name)
        reports[period] = payload
    if latest_daily.exists():
        payload = json.loads(latest_daily.read_text(encoding="utf-8"))
        period = str((payload.get("target") or {}).get("period") or "")
        if period:
            reports[period] = payload
    return reports


def selector_lab(
    decisions: Sequence[Decision],
    actual_by_period: Mapping[str, set[int]],
    daily_by_period: Mapping[str, Mapping[str, Any]],
    *,
    top_limit: int,
) -> dict[str, Any]:
    settled = [row for row in decisions if row["period"] in actual_by_period and row["period"] in daily_by_period]
    return {
        "line_probe": line_probe(settled, actual_by_period, daily_by_period),
        "pair_policies": pair_policies(settled, actual_by_period, daily_by_period, top_limit=top_limit),
        "portfolio_policies": portfolio_policies(settled, actual_by_period, daily_by_period, top_limit=top_limit),
    }


def current_selector_view(
    current: Decision,
    daily: Mapping[str, Any],
    *,
    top_limit: int,
) -> dict[str, Any]:
    line_pair = choose_line_anchor_pair(current, daily, top_limit)
    line_portfolio = choose_line_diverse5(current, daily, top_limit)
    return {
        "line_anchor_pair": [recommendation_item(row) for row in line_pair],
        "line_diverse5": [recommendation_item(row) for row in line_portfolio],
        "line_diverse5_copy_text": "\n".join(copy_text(row["ticket"]) for row in line_portfolio),
    }


def line_probe(
    decisions: Sequence[Decision],
    actual_by_period: Mapping[str, set[int]],
    daily_by_period: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    pick_rows: dict[str, list[int]] = {}
    pool_rows: dict[str, list[int]] = {}
    for row in decisions:
        actual = actual_by_period[row["period"]]
        for key, values in line_sets(daily_by_period[row["period"]]).items():
            if key.endswith("_pick"):
                pick_rows.setdefault(key, []).append(len(values & actual))
            if key.endswith("_pool"):
                pool_rows.setdefault(key, []).append(len(values & actual))
    return {
        "pick5": {key: summarize_hits(values) for key, values in sorted(pick_rows.items())},
        "pool12": {key: summarize_hits(values) for key, values in sorted(pool_rows.items())},
    }


def pair_policies(
    decisions: Sequence[Decision],
    actual_by_period: Mapping[str, set[int]],
    daily_by_period: Mapping[str, Mapping[str, Any]],
    *,
    top_limit: int,
) -> dict[str, Any]:
    policies = {
        "upstream_first2": lambda row, daily: upstream_first2(row),
        "line_anchor_plus_contrast": lambda row, daily: choose_line_anchor_pair(row, daily, top_limit),
        "upstream_top1_plus_line": lambda row, daily: choose_top1_plus_line(row, daily, top_limit),
    }
    return {
        name: evaluate_pair(decisions, actual_by_period, daily_by_period, chooser)
        for name, chooser in policies.items()
    }


def portfolio_policies(
    decisions: Sequence[Decision],
    actual_by_period: Mapping[str, set[int]],
    daily_by_period: Mapping[str, Mapping[str, Any]],
    *,
    top_limit: int,
) -> dict[str, Any]:
    policies = {
        "upstream_main5": lambda row, daily: upstream_main5(row),
        "line_diverse5": lambda row, daily: choose_line_diverse5(row, daily, top_limit),
    }
    return {
        name: evaluate_portfolio(decisions, actual_by_period, daily_by_period, chooser)
        for name, chooser in policies.items()
    }


def evaluate_pair(
    decisions: Sequence[Decision],
    actual_by_period: Mapping[str, set[int]],
    daily_by_period: Mapping[str, Mapping[str, Any]],
    chooser: Any,
) -> dict[str, Any]:
    rows = []
    for row in decisions:
        chosen = chooser(row, daily_by_period[row["period"]])
        rows.append(pair_row(row["period"], chosen, actual_by_period[row["period"]]))
    return {"summary": summarize_pair(rows), "recent_rows": rows[-RECENT_WINDOW:]}


def evaluate_portfolio(
    decisions: Sequence[Decision],
    actual_by_period: Mapping[str, set[int]],
    daily_by_period: Mapping[str, Mapping[str, Any]],
    chooser: Any,
) -> dict[str, Any]:
    rows = []
    for row in decisions:
        chosen = chooser(row, daily_by_period[row["period"]])
        rows.append(portfolio_row(row["period"], chosen, actual_by_period[row["period"]]))
    return {"summary": summarize_portfolio(rows), "recent_rows": rows[-RECENT_WINDOW:]}


def upstream_first2(row: Decision) -> list[dict[str, Any]]:
    return upstream_main5(row)[:2]


def upstream_main5(row: Decision) -> list[dict[str, Any]]:
    main = (row["payload"].get("portfolio") or {}).get("main") or []
    return [
        {
            "ticket": normalize_ticket(item["ticket"]),
            "rank": index,
            "score": float(item.get("verifier_score") or item.get("score") or 0.0),
            "source_layer": item.get("source_layer") or "",
        }
        for index, item in enumerate(main[:PORTFOLIO_SIZE], start=1)
    ]


def choose_line_anchor_pair(row: Decision, daily: Mapping[str, Any], top_limit: int) -> list[dict[str, Any]]:
    candidates = candidates_for(row, top_limit)
    first = choose_by_score(candidates, daily, {"mpick": 4.0, "mpool": 1.4, "score": 1.0, "rank": 0.25})
    second = choose_low_overlap(
        candidates,
        first,
        daily,
        {"rpool": 1.2, "fpool": 0.8, "score": 1.0, "tfsum": 0.03},
    )
    return [first, second]


def choose_top1_plus_line(row: Decision, daily: Mapping[str, Any], top_limit: int) -> list[dict[str, Any]]:
    candidates = candidates_for(row, top_limit)
    first = candidates[0]
    second = choose_low_overlap(
        candidates,
        first,
        daily,
        {"mpick": 3.0, "mpool": 1.3, "score": 1.0, "rank": 0.15},
    )
    return [first, second]


def choose_line_diverse5(row: Decision, daily: Mapping[str, Any], top_limit: int) -> list[dict[str, Any]]:
    candidates = candidates_for(row, top_limit)
    seed = choose_by_score(candidates, daily, {"mpick": 3.0, "mpool": 1.4, "score": 1.0, "rank": 0.25})
    chosen = [seed]
    while len(chosen) < PORTFOLIO_SIZE:
        rest = diverse_rest(candidates, chosen, MAX_DIVERSE_OVERLAP)
        selected = choose_by_score(
            rest,
            daily,
            {"mpool": 1.0, "fpool": 0.8, "rpool": 0.8, "score": 1.0, "rank": 0.1, "tfsum": 0.03},
        )
        chosen.append(selected)
    return chosen


def candidates_for(row: Decision, top_limit: int) -> list[dict[str, Any]]:
    top = (row["payload"].get("top_k") or [])[:top_limit]
    freq = Counter(number for item in top for number in item.get("ticket") or [])
    return [candidate_item(item, index, freq) for index, item in enumerate(top, start=1)]


def candidate_item(item: Mapping[str, Any], rank: int, freq: Counter[int]) -> dict[str, Any]:
    values = normalize_ticket(item.get("ticket") or [])
    return {
        "ticket": values,
        "rank": rank,
        "score": float(item.get("score") or item.get("verifier_score") or 0.0),
        "source_layer": item.get("source_layer") or "",
        "topfreq_sum": sum(freq[number] for number in values),
        "topfreq_max": max(freq[number] for number in values),
    }


def choose_low_overlap(
    candidates: Sequence[Mapping[str, Any]],
    first: Mapping[str, Any],
    daily: Mapping[str, Any],
    weights: Mapping[str, float],
) -> dict[str, Any]:
    rows = [
        dict(item)
        for item in candidates
        if item["ticket"] != first["ticket"] and overlap(item["ticket"], first["ticket"]) <= 1
    ]
    if not rows:
        rows = [dict(item) for item in candidates if item["ticket"] != first["ticket"]]
    return choose_by_score(rows, daily, weights)


def diverse_rest(
    candidates: Sequence[Mapping[str, Any]],
    chosen: Sequence[Mapping[str, Any]],
    max_overlap: int,
) -> list[dict[str, Any]]:
    chosen_tickets = {item["ticket"] for item in chosen}
    rows = [
        dict(item)
        for item in candidates
        if item["ticket"] not in chosen_tickets
        and max(overlap(item["ticket"], other["ticket"]) for other in chosen) <= max_overlap
    ]
    if rows:
        return rows
    return [dict(item) for item in candidates if item["ticket"] not in chosen_tickets]


def choose_by_score(
    candidates: Sequence[Mapping[str, Any]],
    daily: Mapping[str, Any],
    weights: Mapping[str, float],
) -> dict[str, Any]:
    sets = line_sets(daily)
    scored = [(line_score(item, sets, weights), int(item["rank"]), dict(item)) for item in candidates]
    return max(scored, key=lambda row: (row[0], -row[1]))[2]


def line_score(item: Mapping[str, Any], sets: Mapping[str, set[int]], weights: Mapping[str, float]) -> float:
    current = set(item["ticket"])
    return (
        float(weights.get("score", 0.0)) * float(item.get("score") or 0.0)
        - float(weights.get("rank", 0.0)) * math.log(float(item["rank"]))
        + float(weights.get("mpick", 0.0)) * len(current & sets.get("mingpan_pick", set()))
        + float(weights.get("mpool", 0.0)) * len(current & sets.get("mingpan_pool", set()))
        + float(weights.get("fpool", 0.0)) * len(current & sets.get("fusion_pool", set()))
        + float(weights.get("rpool", 0.0)) * len(current & sets.get("residual_pool", set()))
        - float(weights.get("tfsum", 0.0)) * float(item.get("topfreq_sum") or 0.0)
    )


def line_sets(daily: Mapping[str, Any]) -> dict[str, set[int]]:
    result: dict[str, set[int]] = {}
    for line in daily.get("three_lines") or []:
        key = str(line.get("key") or "")
        result[f"{key}_pick"] = set_from(line.get("pick5") or [])
        result[f"{key}_pool"] = set_from(line.get("pool12") or [])
    for line in daily.get("experiment_lines") or []:
        if line.get("source") == "residual_attention":
            ticket = line.get("ticket") or {}
            result["residual_pick"] = set_from(ticket.get("pick5") or [])
            result["residual_pool"] = set_from(ticket.get("pool12") or [])
    return result


def pair_row(period: str, tickets: Sequence[Mapping[str, Any]], actual: set[int]) -> dict[str, Any]:
    rows = [ticket_row(period, item, actual) for item in tickets]
    union = set().union(*(set(row["ticket"]) for row in rows))
    return {
        "period": period,
        "tickets": rows,
        "best_hits": max(row["hits"] for row in rows),
        "union_hits": len(union & actual),
        "union_size": len(union),
        "pair_overlap": overlap(rows[0]["ticket"], rows[1]["ticket"]),
        "copy_text": "\n".join(row["copy_text"] for row in rows),
    }


def portfolio_row(period: str, tickets: Sequence[Mapping[str, Any]], actual: set[int]) -> dict[str, Any]:
    rows = [ticket_row(period, item, actual) for item in tickets]
    union = set().union(*(set(row["ticket"]) for row in rows))
    return {
        "period": period,
        "tickets": rows,
        "best_hits": max(row["hits"] for row in rows),
        "union_hits": len(union & actual),
        "union_size": len(union),
        "copy_text": "\n".join(row["copy_text"] for row in rows),
    }


def ticket_row(period: str, item: Mapping[str, Any], actual: set[int]) -> dict[str, Any]:
    values = normalize_ticket(item["ticket"])
    hits = sorted(set(values) & actual)
    return {
        "period": period,
        "ticket": list(values),
        "copy_text": copy_text(values),
        "hits": len(hits),
        "hit_numbers": hits,
        "rank": item.get("rank"),
        "source_layer": item.get("source_layer") or "",
    }


def summarize_pair(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "best": summarize_hits([int(row["best_hits"]) for row in rows]),
        "union": summarize_hits([int(row["union_hits"]) for row in rows]),
        "avg_pair_overlap": average([int(row["pair_overlap"]) for row in rows]),
        "avg_union_size": average([int(row["union_size"]) for row in rows]),
    }


def summarize_portfolio(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "best": summarize_hits([int(row["best_hits"]) for row in rows]),
        "union": summarize_hits([int(row["union_hits"]) for row in rows]),
        "avg_union_size": average([int(row["union_size"]) for row in rows]),
    }


def summarize_hits(values: Sequence[int]) -> dict[str, Any]:
    vals = [int(value) for value in values]
    if not vals:
        return {"periods": 0, "avg": 0.0, "recent_avg": 0.0, "ge2": 0, "ge3": 0, "ge4": 0, "ge5": 0}
    recent = vals[-RECENT_WINDOW:]
    return {
        "periods": len(vals),
        "avg": round(sum(vals) / len(vals), 4),
        "recent_avg": round(sum(recent) / len(recent), 4),
        "ge2": sum(value >= 2 for value in vals),
        "ge3": sum(value >= 3 for value in vals),
        "ge4": sum(value >= 4 for value in vals),
        "ge5": sum(value >= 5 for value in vals),
        "zero_or_one": sum(value <= 1 for value in vals),
        "min": min(vals),
        "max": max(vals),
    }


def recommendation_item(item: Mapping[str, Any]) -> dict[str, Any]:
    values = normalize_ticket(item["ticket"])
    return {
        "ticket": list(values),
        "copy_text": copy_text(values),
        "rank": item.get("rank"),
        "source_layer": item.get("source_layer") or "",
        "score": item.get("score"),
        "topfreq_sum": item.get("topfreq_sum"),
        "topfreq_max": item.get("topfreq_max"),
    }


def normalize_ticket(values: Sequence[int]) -> Ticket:
    result = tuple(sorted(int(value) for value in values))
    if len(result) != 5 or len(set(result)) != 5:
        raise ValueError(f"invalid xuan5 ticket: {values}")
    return result


def set_from(values: Sequence[int]) -> set[int]:
    return {int(value) for value in values}


def overlap(left: Sequence[int], right: Sequence[int]) -> int:
    return len(set(left) & set(right))


def copy_text(values: Sequence[int]) -> str:
    return "-".join(f"{int(number):02d}" for number in values)


def average(values: Sequence[int]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
