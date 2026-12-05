#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fuse pure mingpan signals, including same-chart 20/8 windows."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_LEGACY_DIR = _Path(__file__).resolve().parents[1]
for _sub in ("runner", "core", "tools"):
    _sub_path = str(_LEGACY_DIR / _sub)
    if _sub_path not in _sys.path:
        _sys.path.insert(0, _sub_path)
# co-llm/vendor 加入，让 `from iztro.tools.gen_mingpan import ...` 可解析
_COLLM_ROOT = _Path(__file__).resolve().parents[4]
_vendor_path = str(_COLLM_ROOT / "vendor")
if _vendor_path not in _sys.path:
    _sys.path.insert(0, _vendor_path)
_LEGACY_MINGPAN_BOOTSTRAP_DONE = True


import itertools
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

import experiment_playtype_profit as profit
from mingpan_line_fusion_report import format_markdown
from mingpan_line_fusion_slots import search_slot_templates, slot_ticket


PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "fusion_meta_experiment"
REPORT_JSON = OUTPUT_DIR / "keno8_mingpan_line_fusion.json"
REPORT_MD = OUTPUT_DIR / "keno8_mingpan_line_fusion.md"
VALIDATION_JSON = PROJECT_ROOT / "reports" / "mingpan_last180" / "keno8_validation.json"
SAME_JSON = OUTPUT_DIR / "keno8_mingpan_same_chart_window_sweep.json"
PRED_JSON = PROJECT_ROOT / "reports" / "mingpan_prediction" / "keno8_prediction.json"
PICK_SIZE, DANTUO_NOTES, SPLIT = 5, 10, 120
SOURCES = ("ming_pick", "ming_ranked", "ming_pool", "ming_dt_pool", "same20_lift", "same8_pool")


@dataclass(frozen=True)
class Config:
    ming: float
    ranked: float
    same20: float
    same8: float
    pool: float
    same8_quota: int
    unique_bonus: float


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def unique(values: Sequence[int]) -> list[int]:
    result: list[int] = []
    for value in values:
        number = int(value)
        if 1 <= number <= 80 and number not in result:
            result.append(number)
    return result


def same_rows(report: Mapping[str, Any], name: str) -> dict[str, Mapping[str, Any]]:
    row = next(item for item in report["all_reports"] if item["name"] == name)
    return {str(item["period"]): item for item in row["rows"] if item["status"] == "tested"}


def period_sources(row: Mapping[str, Any], same20: Mapping[str, Any], same8: Mapping[str, Any]) -> dict[str, list[int]]:
    dantuo = row["dantuo"]
    return {
        "ming_pick": unique(row["pick5"]),
        "ming_ranked": unique(row["ranked_pool"]),
        "ming_pool": unique(row["pool15"]),
        "ming_dt_pool": unique(dantuo["dan"] + dantuo["tuo"]),
        "same20_lift": unique(same20["ticket"]),
        "same8_pool": unique(same8["ticket"]),
    }


def load_points() -> list[dict[str, Any]]:
    validation = read_json(VALIDATION_JSON)
    same = read_json(SAME_JSON)
    same20 = same_rows(same, "sample_20_lift_top5")
    same8 = same_rows(same, "sample_8_count_top15")
    rows = []
    for row in validation["rows"]:
        period = str(row["period"])
        sources = period_sources(row, same20[period], same8[period])
        rows.append({"period": period, "actual": set(row["actual_numbers"]), "sources": sources})
    return rows


def current_sources() -> dict[str, list[int]]:
    pred = read_json(PRED_JSON)
    same = read_json(SAME_JSON)
    play = pred["play_suggestions"]
    dantuo = play["dantuo"]
    return {
        "ming_pick": unique(play["pick5"]["numbers"]),
        "ming_ranked": unique(play["ranked_pool"]),
        "ming_pool": unique(pred["pool15"]),
        "ming_dt_pool": unique(dantuo["dan"] + dantuo["tuo"]),
        "same20_lift": current_numbers(same, "sample_20_lift_top5"),
        "same8_pool": current_numbers(same, "sample_8_count_top15"),
    }


def current_numbers(report: Mapping[str, Any], name: str) -> list[int]:
    rows = report["current_top_pick5"] + report["current_top_pool15"]
    for row in rows:
        if row["name"] == name:
            return unique(row["numbers"])
    available = [str(row.get("name")) for row in rows]
    raise ValueError(f"same-chart current numbers missing config {name!r}; available={available}")
def config_grid() -> list[Config]:
    rows: list[Config] = []
    for ming, ranked, same20, same8, pool in itertools.product((0.6, 1.0, 1.4), (0.0, 0.5, 0.9), (0.8, 1.2, 1.6), (0.3, 0.7, 1.1), (0.0, 0.25)):
        for quota in (0, 1, 2):
            for bonus in (0.0, 0.15, 0.3):
                rows.append(Config(ming, ranked, same20, same8, pool, quota, bonus))
    return rows


def rank_numbers(sources: Mapping[str, Sequence[int]], cfg: Config) -> list[int]:
    scores: defaultdict[int, float] = defaultdict(float)
    support: Counter[int] = Counter()
    add_rank(scores, support, sources["ming_pick"], cfg.ming, 5)
    add_rank(scores, support, sources["ming_ranked"], cfg.ranked, 15)
    add_rank(scores, support, sources["same20_lift"], cfg.same20, 5)
    add_rank(scores, support, sources["same8_pool"], cfg.same8, 15)
    add_rank(scores, support, sources["ming_pool"], cfg.pool, 15)
    add_rank(scores, support, sources["ming_dt_pool"], cfg.pool, 8)
    for number in list(scores):
        if support[number] == 1:
            scores[number] += cfg.unique_bonus
    return sorted(range(1, 81), key=lambda number: (-scores[number], number))


def add_rank(scores: defaultdict[int, float], support: Counter[int], values: Sequence[int], weight: float, depth: int) -> None:
    for index, number in enumerate(values[:depth]):
        scores[int(number)] += weight * (depth - index) / depth
        support[int(number)] += 1
def pick5(sources: Mapping[str, Sequence[int]], cfg: Config) -> list[int]:
    ranked = rank_numbers(sources, cfg)
    forced = [number for number in ranked if number in set(sources["same8_pool"][:15])][: cfg.same8_quota]
    return fill_ticket(forced, ranked, PICK_SIZE)


def fill_ticket(seed: Sequence[int], ranked: Sequence[int], size: int) -> list[int]:
    result = unique(seed)
    for number in ranked:
        if number not in result:
            result.append(number)
        if len(result) == size:
            return result
    raise ValueError("cannot fill ticket")
def evaluate_pick(points: Sequence[Mapping[str, Any]], cfg: Config) -> dict[str, Any]:
    hits = [len(set(pick5(row["sources"], cfg)) & row["actual"]) for row in points]
    return metric(hits, profit.NOTE_COST * len(hits))


def evaluate_dantuo(points: Sequence[Mapping[str, Any]], cfg: Config) -> dict[str, Any]:
    hits, payouts = [], []
    for row in points:
        best, payout = dantuo_result(rank_numbers(row["sources"], cfg), row["actual"])
        hits.append(best)
        payouts.append(payout)
    return metric(hits, profit.NOTE_COST * DANTUO_NOTES * len(hits), payouts)


def dantuo_result(ranked: Sequence[int], actual: set[int]) -> tuple[int, float]:
    dan, tuo = list(ranked[:2]), list(ranked[2:7])
    tickets = [dan + list(combo) for combo in itertools.combinations(tuo, 3)]
    hits = [len(set(ticket) & actual) for ticket in tickets]
    payout = sum(profit.PAYOUTS[PICK_SIZE].get(hit, 0.0) for hit in hits)
    return max(hits), payout


def metric(hits: Sequence[int], cost: float, payouts: Sequence[float] | None = None) -> dict[str, Any]:
    payout = sum(payouts) if payouts is not None else sum(profit.PAYOUTS[PICK_SIZE].get(hit, 0.0) for hit in hits)
    return {"n": len(hits), "avg": round(mean(hits), 4), "ge3": sum(hit >= 3 for hit in hits), "ge4": sum(hit >= 4 for hit in hits), "ge5": sum(hit >= 5 for hit in hits), "payout": round(payout, 2), "cost": round(cost, 2), "net": round(payout - cost, 2), "roi": round(payout / cost, 4), "exact": dict(sorted(Counter(hits).items()))}


def source_metrics(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for name in SOURCES:
        hits = [len(set(row["sources"][name][:PICK_SIZE]) & row["actual"]) for row in points]
        rows.append({"name": name, "pick5": metric(hits, profit.NOTE_COST * len(hits))})
    return rows


def union_upper(points: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    hits, upper, sizes, unique_hits = [], [], [], Counter()
    for row in points:
        owner = owner_map(row["sources"])
        union = set(owner)
        actual_hits = union & row["actual"]
        hits.append(len(actual_hits))
        upper.append(min(PICK_SIZE, len(actual_hits)))
        sizes.append(len(union))
        unique_hits.update(unique_hit_sources(owner, actual_hits))
    return {"avg_union_size": round(mean(sizes), 4), "union_coverage": metric_no_money(hits), "pick5_upper": metric_no_money(upper), "unique_hit_sources": dict(unique_hits)}


def owner_map(sources: Mapping[str, Sequence[int]]) -> dict[int, list[str]]:
    owners: dict[int, list[str]] = defaultdict(list)
    for name, values in sources.items():
        for number in unique(values[:15]):
            owners[number].append(name)
    return dict(owners)


def unique_hit_sources(owners: Mapping[int, list[str]], actual_hits: set[int]) -> list[str]:
    return [owners[number][0] for number in actual_hits if len(owners[number]) == 1]


def metric_no_money(hits: Sequence[int]) -> dict[str, Any]:
    return {"n": len(hits), "avg": round(mean(hits), 4), "ge3": sum(hit >= 3 for hit in hits), "ge4": sum(hit >= 4 for hit in hits), "ge5": sum(hit >= 5 for hit in hits), "max": max(hits), "exact": dict(sorted(Counter(hits).items()))}


def evaluated_configs(points: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    cal, val = points[:SPLIT], points[SPLIT:]
    rows = []
    for cfg in config_grid():
        rows.append({"config": asdict(cfg), "cal_pick5": evaluate_pick(cal, cfg), "val_pick5": evaluate_pick(val, cfg), "cal_dantuo": evaluate_dantuo(cal, cfg), "val_dantuo": evaluate_dantuo(val, cfg)})
    return rows


def select_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "pick5_avg_selected": max(rows, key=lambda row: score_pick(row["cal_pick5"])),
        "pick5_ge5_selected": max(rows, key=lambda row: score_ge5(row["cal_pick5"])),
        "dantuo_ge5_selected": max(rows, key=lambda row: score_ge5(row["cal_dantuo"])),
        "validation_pick5_ref": max(rows, key=lambda row: score_pick(row["val_pick5"])),
        "validation_dantuo_ref": max(rows, key=lambda row: score_ge5(row["val_dantuo"])),
    }


def score_pick(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["avg"], row["ge4"], row["ge3"], row["roi"]
def score_ge5(row: Mapping[str, Any]) -> tuple[float, ...]:
    return row["ge5"], row["roi"], row["avg"], row["ge4"]


def current_block(selected: Mapping[str, Any], slot_templates: Mapping[str, Any]) -> dict[str, Any]:
    sources = current_sources()
    pred = read_json(PRED_JSON)
    result = {"period": pred["target"]["period"], "source_tickets": sources}
    for name in ("pick5_avg_selected", "pick5_ge5_selected", "dantuo_ge5_selected"):
        cfg = Config(**selected[name]["config"])
        ranked = rank_numbers(sources, cfg)
        result[name] = {"pick5": pick5(sources, cfg), "dantuo20": {"dan": ranked[:2], "tuo": ranked[2:7]}}
    slots = [tuple(slot) for slot in slot_templates["no_drop_template"]["slots"]]
    result["slot_no_drop_template"] = {"pick5": slot_ticket(sources, slots), "slots": slot_templates["no_drop_template"]["slots"]}
    return result


def build_report() -> dict[str, Any]:
    points = load_points()
    rows = evaluated_configs(points)
    selected = select_rows(rows)
    slot_templates = search_slot_templates(points)
    return {
        "scope": [len(points), points[0]["period"], points[-1]["period"]],
        "split": {"calibration": SPLIT, "validation": len(points) - SPLIT},
        "source_metrics": {"all180": source_metrics(points), "validation60": source_metrics(points[SPLIT:])},
        "upper_bound": union_upper(points),
        "selected": selected,
        "slot_templates": slot_templates,
        "current": current_block(selected, slot_templates),
        "report_digest": report_digest(),
    }


def report_digest() -> dict[str, Any]:
    precision = read_json(PROJECT_ROOT / "reports" / "mingpan_precision" / "keno8_mingpan_precision_search.json")["current"]
    directional = read_json(OUTPUT_DIR / "keno8_directional_neighbor_fusion.json")["current"]
    mystic_shape = read_json(OUTPUT_DIR / "keno8_mystic_shape_profit.json")["current"]
    return {
        "same_chart_window": read_json(SAME_JSON)["top_pick5"][:6],
        "mingpan_validation": read_json(VALIDATION_JSON)["metrics"],
        "precision_tickets": {
            "fixed_last100_profit": precision["fixed_last100_profit"]["ticket"],
            "offset_last40_profit": precision["offset_last40_profit"]["ticket"],
        },
        "directional_ticket": directional["ticket"],
        "mystic_shape_tickets": {
            "run4_profit": mystic_shape["run4_profit_ticket"],
            "cluster_avg": mystic_shape["cluster_avg_ticket"],
        },
    }


def write_outputs(report: Mapping[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(format_markdown(report), encoding="utf-8")


def main() -> int:
    report = build_report()
    write_outputs(report)
    print(f"[OK] wrote {REPORT_MD}")
    print(f"[OK] wrote {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
