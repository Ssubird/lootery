"""Stage64 - zone rebound anchors and visual shape-pattern signals.

The experiment tests two ideas:
1. 8x10 zones: when a zone was cold in the previous draw, which anchors lead
   the rebound?
2. Shape patterns on the trend chart: repeat, diagonal, near-neighbor, and
   zone-cluster candidates.

All trainable statistics are walk-forward and use only draws before the target
period.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.optimization.cover_design import greedy_cover_tickets
from co_data_mingpan.negative_pool_core.common import (
    BuyStrategy,
    Plan,
    bet_summary,
    complete_ranking,
    fushi,
    hit_summary,
    pool_hits,
    ticket_eval,
)
from co_data_mingpan.negative_pool_core import records as stage61

TRAIN_FRACTION = 0.5
EIGHT_ZONES = tuple(tuple(range(start, start + 10)) for start in range(1, 81, 10))
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v98_stage64_zone_shape_signals_20260527"


@dataclass(frozen=True)
class Stage64Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class PlanBuilder:
    name: str
    family: str
    build: Callable[[int, stage61.Record, "SignalCache"], Plan]


class SignalCache:
    def __init__(self, history_rows: Sequence[stage61.Draw], period_to_index: Mapping[str, int]) -> None:
        self.history_rows = tuple(history_rows)
        self.period_to_index = dict(period_to_index)
        self._anchor_tables: dict[int, dict[int, list[dict[str, Any]]]] = {}
        self._shape_stats: dict[int, tuple[dict[tuple[str, int], list[int]], float]] = {}

    def history_index(self, period: str) -> int:
        if period not in self.period_to_index:
            raise ValueError(f"period missing from history: {period}")
        return self.period_to_index[period]

    def anchor_table(self, end_index: int) -> dict[int, list[dict[str, Any]]]:
        if end_index not in self._anchor_tables:
            self._anchor_tables[end_index] = _anchor_table(self.history_rows, end_index=end_index)
        return self._anchor_tables[end_index]

    def shape_stats(self, end_index: int) -> tuple[dict[tuple[str, int], list[int]], float]:
        if end_index not in self._shape_stats:
            self._shape_stats[end_index] = _shape_stats(self.history_rows, end_index=end_index)
        return self._shape_stats[end_index]


def run(config: Stage64Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    period_to_index = {row.period: index for index, row in enumerate(history_rows)}
    cache = SignalCache(history_rows, period_to_index)
    builders = _plan_builders()
    plan_cache = _plan_cache(records, builders, cache)
    strategies = _strategies()
    payload = {
        "stage": "stage64_zone_shape_signals",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "zone_rebound_anchors_and_shape_patterns_can_improve_downstream_rankings",
        "config": _config_payload(config),
        "history_anchor_table": _full_anchor_table(history_rows),
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "signal_layer": _signal_layer(records, cache),
        "pool_layer": _pool_layer(records, plan_cache),
        "buy_layer": _buy_layer(records, plan_cache, strategies),
        "forward": _forward(config.live_forecast_path, history_rows, builders, cache),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage64Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "train_fraction": TRAIN_FRACTION,
        "zones": "8 zones of 10 numbers",
        "shape_features": ["repeat", "diag1", "near2", "zone_cluster"],
    }


def _plan_builders() -> list[PlanBuilder]:
    return [
        PlanBuilder("baseline_positive", "baseline", _baseline_plan),
        PlanBuilder("zone_anchor_top1_boost", "zone_rebound", lambda i, r, c: _boost_plan(i, r, c, _zone_candidates(i, r, c, top_per_zone=1))),
        PlanBuilder("zone_anchor_top3_boost", "zone_rebound", lambda i, r, c: _boost_plan(i, r, c, _zone_candidates(i, r, c, top_per_zone=3))),
        PlanBuilder("shape_diag10_boost", "shape_pattern", lambda i, r, c: _boost_plan(i, r, c, _diag_candidates(r, count=10))),
        PlanBuilder("shape_score10_boost", "shape_pattern", lambda i, r, c: _boost_plan(i, r, c, _shape_candidates(i, r, c, count=10))),
        PlanBuilder("zone_shape_combo_boost", "combined", lambda i, r, c: _boost_plan(i, r, c, _combo_candidates(i, r, c))),
        PlanBuilder("zone_anchor_after10", "zone_rebound_after_top10", lambda i, r, c: _after_top_plan(r, _zone_candidates(i, r, c, top_per_zone=3))),
        PlanBuilder("shape_score_after10", "shape_pattern_after_top10", lambda i, r, c: _after_top_plan(r, _shape_candidates(i, r, c, count=10))),
        PlanBuilder("zone_shape_after10", "combined_after_top10", lambda i, r, c: _after_top_plan(r, _combo_candidates(i, r, c))),
    ]


def _baseline_plan(index: int, row: stage61.Record, cache: SignalCache) -> Plan:
    ranking = complete_ranking(row.state.positive)
    return Plan("baseline_positive", "baseline", ranking, ranking[:40], ())


def _boost_plan(index: int, row: stage61.Record, cache: SignalCache, candidates: Sequence[int]) -> Plan:
    promoted = tuple(int(number) for number in candidates)
    ranking = complete_ranking(promoted + tuple(row.state.positive))
    return Plan("boosted", "shadow", ranking, ranking[:40], ())


def _after_top_plan(row: stage61.Record, candidates: Sequence[int]) -> Plan:
    base = tuple(row.state.positive)
    prefix = base[:10]
    promoted = tuple(number for number in candidates if number not in set(prefix))
    ranking = complete_ranking(prefix + promoted + base[10:])
    return Plan("after_top10", "shadow", ranking, ranking[:40], ())


def _plan_cache(records: Sequence[stage61.Record], builders: Sequence[PlanBuilder], cache: SignalCache) -> dict[str, list[Plan]]:
    return {
        builder.name: [builder.build(cache.history_index(row.period), row, cache) for row in records]
        for builder in builders
    }


def _zone_candidates(index: int, row: stage61.Record, cache: SignalCache, *, top_per_zone: int) -> tuple[int, ...]:
    table = cache.anchor_table(index)
    previous = row.temporal.previous_draw
    values: list[int] = []
    for zone_index, zone in enumerate(EIGHT_ZONES):
        if sum(number in previous for number in zone) > 1:
            continue
        values.extend(int(item["number"]) for item in table.get(zone_index, [])[:top_per_zone])
    return _unique(values)


def _combo_candidates(index: int, row: stage61.Record, cache: SignalCache) -> tuple[int, ...]:
    return _unique(_zone_candidates(index, row, cache, top_per_zone=1) + _shape_candidates(index, row, cache, count=10))


def _diag_candidates(row: stage61.Record, *, count: int) -> tuple[int, ...]:
    previous = row.temporal.previous_draw
    values = [
        number for number in stage61.NUMBER_UNIVERSE
        if (number - 1 in previous) or (number + 1 in previous)
    ]
    return tuple(sorted(values, key=lambda number: (-row.state.support[number], number))[:count])


def _shape_candidates(index: int, row: stage61.Record, cache: SignalCache, *, count: int) -> tuple[int, ...]:
    stats, prior = cache.shape_stats(index)
    scored = [
        (_shape_score(row, number, stats=stats, prior=prior), -row.state.support[number], number)
        for number in stage61.NUMBER_UNIVERSE
    ]
    return tuple(number for _, _, number in sorted(scored)[:count])


def _shape_score(
    row: stage61.Record,
    number: int,
    *,
    stats: Mapping[tuple[str, int], Sequence[int]],
    prior: float,
) -> float:
    risk = 0.0
    for feature in _shape_features(row.temporal.previous_draw, number):
        hits, total = stats.get(feature, (0, 0))
        probability = (float(hits) + 50.0 * prior) / (float(total) + 50.0)
        risk += math.log(max(probability, 1e-9))
    return -risk


def _shape_features(previous: Sequence[int] | frozenset[int], number: int) -> tuple[tuple[str, int], ...]:
    prev = set(previous)
    zone = _zone_index(number)
    zone_count = sum(value in prev for value in EIGHT_ZONES[zone])
    return (
        ("repeat", int(number in prev)),
        ("diag1", int((number - 1 in prev) or (number + 1 in prev))),
        ("near2", int(any(number + delta in prev for delta in (-2, -1, 1, 2)))),
        ("zone_cluster", min(zone_count, 5)),
    )


def _anchor_table(history_rows: Sequence[stage61.Draw], *, end_index: int) -> dict[int, list[dict[str, Any]]]:
    tables: dict[int, list[dict[str, Any]]] = {}
    for zone_index, zone in enumerate(EIGHT_ZONES):
        rebound = 0
        counts = {number: 0 for number in zone}
        for previous, current in zip(history_rows[: end_index - 1], history_rows[1:end_index]):
            prev_count = sum(number in previous.numbers for number in zone)
            cur_count = sum(number in current.numbers for number in zone)
            if prev_count <= 1 and cur_count >= 2:
                rebound += 1
                for number in zone:
                    counts[number] += int(number in current.numbers)
        tables[zone_index] = _anchor_rows(counts, rebound)
    return tables


def _anchor_rows(counts: Mapping[int, int], rebound: int) -> list[dict[str, Any]]:
    rows = []
    for number, count in counts.items():
        rate = (float(count) + 5.0 * 0.25) / (float(rebound) + 5.0) if rebound else 0.25
        rows.append({"number": number, "rebound_hits": count, "rebound_periods": rebound, "rate": round(rate, 6), "lift": round(rate / 0.25, 6)})
    return sorted(rows, key=lambda row: (-float(row["rate"]), int(row["number"])))


def _shape_stats(history_rows: Sequence[stage61.Draw], *, end_index: int) -> tuple[dict[tuple[str, int], list[int]], float]:
    stats: dict[tuple[str, int], list[int]] = {}
    hits = 0
    total = 0
    for previous, current in zip(history_rows[: end_index - 1], history_rows[1:end_index]):
        for number in stage61.NUMBER_UNIVERSE:
            label = int(number in current.numbers)
            hits += label
            total += 1
            for feature in _shape_features(previous.numbers, number):
                bucket = stats.setdefault(feature, [0, 0])
                bucket[0] += label
                bucket[1] += 1
    return stats, hits / total if total else 0.25


def _full_anchor_table(history_rows: Sequence[stage61.Draw]) -> list[dict[str, Any]]:
    table = _anchor_table(history_rows, end_index=len(history_rows))
    out = []
    for zone_index, rows in table.items():
        zone = EIGHT_ZONES[zone_index]
        out.append({"zone": f"{min(zone):02d}-{max(zone):02d}", "top4": rows[:4]})
    return out


def _signal_layer(records: Sequence[stage61.Record], cache: SignalCache) -> dict[str, Any]:
    zone_hits: list[int] = []
    shape_hits: list[int] = []
    diag_hits: list[int] = []
    zone_sizes: list[int] = []
    for row in records:
        index = cache.history_index(row.period)
        zone_pool = _zone_candidates(index, row, cache, top_per_zone=1)
        zone_sizes.append(len(zone_pool))
        zone_hits.append(pool_hits(zone_pool, row.actual))
        shape_hits.append(pool_hits(_shape_candidates(index, row, cache, count=10), row.actual))
        diag_hits.append(pool_hits(_diag_candidates(row, count=10), row.actual))
    return {
        "zone_anchor_top1": {**hit_summary(zone_hits), "avg_pool_size": round(stage61._mean(zone_sizes), 6)},
        "shape_score10": hit_summary(shape_hits),
        "shape_diag10": hit_summary(diag_hits),
    }


def _pool_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    rows = {name: {"20": [], "30": [], "40": []} for name in plans}
    for name, plan_rows in plans.items():
        for row, plan in zip(records, plan_rows):
            for size in (20, 30, 40):
                rows[name][str(size)].append(pool_hits(plan.ranking[:size], row.actual))
    return {
        "full": {name: {size: hit_summary(hits) for size, hits in by_size.items()} for name, by_size in rows.items()},
        "split_validation": _pool_split(rows),
        "delta_vs_baseline": _pool_deltas(rows),
    }


def _pool_split(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    split_index = int(len(next(iter(next(iter(rows.values())).values()))) * TRAIN_FRACTION)
    out: dict[str, Any] = {"train_periods": split_index, "by_pool_size": {}}
    for size in ("20", "30", "40"):
        best = max(rows, key=lambda name: stage61._mean(rows[name][size][:split_index]))
        selected = rows[best][size][split_index:]
        baseline = rows["baseline_positive"][size][split_index:]
        out["by_pool_size"][size] = {
            "selected": best,
            "test": hit_summary(selected),
            "baseline_test": hit_summary(baseline),
            "delta_vs_baseline": stage61._delta(selected, baseline),
        }
    return out


def _pool_deltas(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    return {
        name: {size: stage61._delta(hits, rows["baseline_positive"][size]) for size, hits in by_size.items()}
        for name, by_size in rows.items()
        if name != "baseline_positive"
    }


def _strategies() -> list[BuyStrategy]:
    return [
        BuyStrategy("xuan5_single_top5", "xuan5", "single", lambda plan: [tuple(plan.ranking[:5])]),
        BuyStrategy("xuan5_fushi_top10", "xuan5", "fushi", lambda plan: fushi(plan.ranking[:10], k=5)),
        BuyStrategy("xuan5_wheel10_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:10], k=5, t=4)),
    ]


def _buy_layer(
    records: Sequence[stage61.Record],
    plans: Mapping[str, Sequence[Plan]],
    strategies: Sequence[BuyStrategy],
) -> dict[str, Any]:
    rows: dict[str, list[dict[str, Any]]] = {}
    for plan_name, plan_rows in plans.items():
        for strategy in strategies:
            rows[f"{plan_name}::{strategy.name}"] = [
                ticket_eval(tickets=strategy.build(plan), actual=row.actual, play=strategy.play)
                for row, plan in zip(records, plan_rows)
            ]
    return {"split_validation": _buy_split(rows), "top_by_test_roi": _top_by_test_roi(rows)}


def _buy_split(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    split_index = int(len(next(iter(rows.values()))) * TRAIN_FRACTION)
    scored = []
    for key, values in rows.items():
        scored.append({"key": key, "train": bet_summary(values[:split_index]), "test": bet_summary(values[split_index:])})
    scored.sort(key=lambda row: (-float(row["train"]["roi"]), -float(row["train"]["hit4plus_rate"]), row["key"]))
    return {"train_periods": split_index, "test_periods": len(next(iter(rows.values()))) - split_index, "top_train": scored[:20]}


def _top_by_test_roi(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    split_index = int(len(next(iter(rows.values()))) * TRAIN_FRACTION)
    summaries = [{"key": key, **bet_summary(values[split_index:])} for key, values in rows.items()]
    return sorted(summaries, key=lambda row: (-float(row["roi"]), -float(row["avg_best_hits"]), row["key"]))[:20]


def _forward(
    path: Path,
    history_rows: Sequence[stage61.Draw],
    builders: Sequence[PlanBuilder],
    cache: SignalCache,
) -> dict[str, Any]:
    live = json.loads(path.read_text(encoding="utf-8"))
    record = stage61.Record(
        period=str(live.get("period")),
        actual=frozenset(),
        top_k=tuple(live.get("top_k") or []),
        state=stage61._support_state(live.get("top_k") or []),
        temporal=stage61._forward_context(history_rows),
    )
    index = len(history_rows)
    plans = {builder.name: builder.build(index, record, cache) for builder in builders}
    return {
        "target_period": record.period,
        "active_zone_anchor_top1": list(_zone_candidates(index, record, cache, top_per_zone=1)),
        "shape_score10": list(_shape_candidates(index, record, cache, count=10)),
        "shape_diag10": list(_diag_candidates(record, count=10)),
        "plans": {name: {"ranking_top20": list(plan.ranking[:20])} for name, plan in plans.items()},
    }


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    pool = payload["pool_layer"]["split_validation"]["by_pool_size"]
    candidates = {
        size: row["selected"] for size, row in pool.items()
        if row["selected"] != "baseline_positive" and float(row["delta_vs_baseline"]["mean_diff"]) > 0
    }
    return {
        "production_allowed": False,
        "shadow_pool_candidates": candidates,
        "recommendation": "keep_as_shadow_feature" if candidates else "not_promoted",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage64_zone_shape_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage64_zone_shape_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage64 - Zone Rebound And Shape Signals", "", f"- generated_at: `{payload['generated_at']}`"]
    lines += [f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})", ""]
    lines += ["## Anchor Table", ""]
    for row in payload["history_anchor_table"]:
        top = ", ".join(f"{item['number']:02d}({item['rate']:.3f}/{item['lift']:.2f})" for item in row["top4"])
        lines.append(f"- {row['zone']}: {top}")
    lines += ["", "## Pool Split", "", "| pool | selected | test avg | baseline avg | delta |", "|---|---|---:|---:|---:|"]
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        lines.append(
            f"| {size} | {row['selected']} | {row['test']['avg_hits']:.3f} | "
            f"{row['baseline_test']['avg_hits']:.3f} | {row['delta_vs_baseline']['mean_diff']:+.3f} |"
        )
    lines += ["", "## Signal Layer", ""]
    for name, row in payload["signal_layer"].items():
        lines.append(f"- `{name}` avg `{row['avg_hits']:.3f}`, ge4 `{row['ge4']}`, max `{row['max']}`")
    lines += ["", "## After Top10 Safe Variants", ""]
    for name in ("zone_anchor_after10", "shape_score_after10", "zone_shape_after10"):
        if name not in payload["pool_layer"]["delta_vs_baseline"]:
            continue
        deltas = payload["pool_layer"]["delta_vs_baseline"][name]
        lines.append(
            f"- `{name}`: pool20 {deltas['20']['mean_diff']:+.3f}, "
            f"pool30 {deltas['30']['mean_diff']:+.3f}, pool40 {deltas['40']['mean_diff']:+.3f}"
        )
    lines += ["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"]
    lines.append(f"- active zone anchors: `{_fmt(payload['forward']['active_zone_anchor_top1'])}`")
    lines.append(f"- shape_score10: `{_fmt(payload['forward']['shape_score10'])}`")
    lines.append(f"- shape_diag10: `{_fmt(payload['forward']['shape_diag10'])}`")
    return "\n".join(lines).rstrip() + "\n"


def _zone_index(number: int) -> int:
    return min(7, max(0, (int(number) - 1) // 10))


def _unique(values: Sequence[int]) -> tuple[int, ...]:
    seen: set[int] = set()
    out: list[int] = []
    for value in values:
        number = int(value)
        if number not in seen:
            out.append(number)
            seen.add(number)
    return tuple(out)


def _fmt(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def _parse_args(argv: Sequence[str] | None = None) -> Stage64Config:
    parser = argparse.ArgumentParser(description="Stage64 zone and shape signals")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument("--live-forecast", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    return Stage64Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(_parse_args(argv))
    print("[stage64] pool split:")
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        print(f"  pool{size}: {row['selected']} delta={row['delta_vs_baseline']['mean_diff']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
