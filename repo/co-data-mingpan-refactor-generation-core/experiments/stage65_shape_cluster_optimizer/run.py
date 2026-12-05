"""Stage65 - broad shape, cluster, and multi-window signal exploration."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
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
WINDOWS = (60, 120, 240)
EIGHT_ZONES = tuple(tuple(range(start, start + 10)) for start in range(1, 81, 10))
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v99_stage65_shape_cluster_optimizer_20260527"


@dataclass(frozen=True)
class Stage65Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class CandidateSelector:
    name: str
    family: str
    build: Callable[[int, stage61.Record, "SignalCache"], tuple[int, ...]]


@dataclass(frozen=True)
class PlanBuilder:
    name: str
    family: str
    build: Callable[[int, stage61.Record, "SignalCache"], Plan]


class SignalCache:
    def __init__(self, history_rows: Sequence[stage61.Draw], period_to_index: Mapping[str, int]) -> None:
        self.history_rows = tuple(history_rows)
        self.period_to_index = dict(period_to_index)
        self._shape_stats: dict[tuple[int, int], tuple[dict[tuple[str, int], list[int]], float]] = {}
        self._anchor_tables: dict[tuple[int, int], dict[int, list[dict[str, Any]]]] = {}

    def history_index(self, period: str) -> int:
        if period not in self.period_to_index:
            raise ValueError(f"period missing from history: {period}")
        return self.period_to_index[period]

    def shape_stats(self, *, index: int, window: int) -> tuple[dict[tuple[str, int], list[int]], float]:
        key = (int(index), int(window))
        if key not in self._shape_stats:
            self._shape_stats[key] = _shape_stats(self.history_rows, end_index=index, window=window)
        return self._shape_stats[key]

    def anchor_table(self, *, index: int, window: int) -> dict[int, list[dict[str, Any]]]:
        key = (int(index), int(window))
        if key not in self._anchor_tables:
            self._anchor_tables[key] = _anchor_table(self.history_rows, end_index=index, window=window)
        return self._anchor_tables[key]


def run(config: Stage65Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    cache = SignalCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    selectors = _selectors()
    builders = _plan_builders(selectors)
    plan_cache = _plan_cache(records, builders, cache)
    strategies = _strategies()
    pool_layer = _pool_layer(records, plan_cache)
    focus_plans = _buy_focus_plan_names(pool_layer)
    payload = {
        "stage": "stage65_shape_cluster_optimizer",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "broad_shape_cluster_signals_can_improve_large_pools_when_inserted_after_top10",
        "config": _config_payload(config),
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "signal_layer": _signal_layer(records, selectors, cache),
        "pool_layer": pool_layer,
        "buy_layer": _buy_layer(records, plan_cache, strategies, focus_plans=focus_plans),
        "forward": _forward(config.live_forecast_path, history_rows, selectors, builders, cache),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage65Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "windows": list(WINDOWS),
        "integration": "after_top10_only",
    }


def _selectors() -> list[CandidateSelector]:
    out = [
        CandidateSelector("cluster_r2_top10", "cluster_band", lambda i, r, c: _cluster_candidates(r, radius=2, count=10)),
        CandidateSelector("cluster_r3_top10", "cluster_band", lambda i, r, c: _cluster_candidates(r, radius=3, count=10)),
        CandidateSelector("diagonal_band2_top10", "diagonal_band", lambda i, r, c: _diagonal_band(r, band=2, count=10)),
        CandidateSelector("near_band3_top10", "near_band", lambda i, r, c: _near_band(r, radius=3, count=10)),
    ]
    for window in WINDOWS:
        out.append(CandidateSelector(f"shape_rich_w{window}_top10", "target_encoded_shape", _shape_selector(window)))
        out.append(CandidateSelector(f"zone_anchor_w{window}_top3", "windowed_zone_anchor", _zone_selector(window)))
    out.append(CandidateSelector("combo_shape240_cluster_zone_top15", "combined", _combo_selector))
    return out


def _shape_selector(window: int) -> Callable[[int, stage61.Record, SignalCache], tuple[int, ...]]:
    return lambda index, row, cache, w=window: _shape_candidates(index, row, cache, window=w, count=10)


def _zone_selector(window: int) -> Callable[[int, stage61.Record, SignalCache], tuple[int, ...]]:
    return lambda index, row, cache, w=window: _zone_candidates(index, row, cache, window=w, top_per_zone=3)


def _combo_selector(index: int, row: stage61.Record, cache: SignalCache) -> tuple[int, ...]:
    values = (
        _shape_candidates(index, row, cache, window=240, count=10)
        + _cluster_candidates(row, radius=2, count=10)
        + _zone_candidates(index, row, cache, window=240, top_per_zone=1)
    )
    return _unique(values)[:15]


def _plan_builders(selectors: Sequence[CandidateSelector]) -> list[PlanBuilder]:
    builders = [PlanBuilder("baseline_positive", "baseline", _baseline_plan)]
    for selector in selectors:
        builders.append(PlanBuilder(f"{selector.name}_after10", selector.family, _after_top_builder(selector)))
    neg = _fixed_negative("anti10_exclude_last")
    shape240 = _selector_by_name(selectors, "shape_rich_w240_top10")
    builders.append(PlanBuilder("shape240_after10_minus_neg10", "shape_plus_negative_filter", _after_top_builder(shape240, negative=neg)))
    return builders


def _baseline_plan(index: int, row: stage61.Record, cache: SignalCache) -> Plan:
    ranking = complete_ranking(row.state.positive)
    return Plan("baseline_positive", "baseline", ranking, ranking[:40], ())


def _after_top_builder(
    selector: CandidateSelector,
    *,
    negative: Callable[[stage61.Record], tuple[int, ...]] | None = None,
) -> Callable[[int, stage61.Record, SignalCache], Plan]:
    def build(index: int, row: stage61.Record, cache: SignalCache) -> Plan:
        prefix = tuple(row.state.positive[:10])
        blocked = set(negative(row)) - set(prefix) if negative else set()
        candidates = tuple(number for number in selector.build(index, row, cache) if number not in set(prefix) | blocked)
        tail = tuple(number for number in row.state.positive[10:] if number not in blocked)
        ranking = complete_ranking(prefix + candidates + tail)
        return Plan(selector.name, selector.family, ranking, ranking[:40], tuple(sorted(blocked)))

    return build


def _fixed_negative(name: str) -> Callable[[stage61.Record], tuple[int, ...]]:
    variants = {variant.name: variant for variant in stage61._variants()}
    return lambda row: tuple(variants[name].build(row))


def _plan_cache(records: Sequence[stage61.Record], builders: Sequence[PlanBuilder], cache: SignalCache) -> dict[str, list[Plan]]:
    return {
        builder.name: [builder.build(cache.history_index(row.period), row, cache) for row in records]
        for builder in builders
    }


def _shape_candidates(
    index: int,
    row: stage61.Record,
    cache: SignalCache,
    *,
    window: int,
    count: int,
) -> tuple[int, ...]:
    stats, prior = cache.shape_stats(index=index, window=window)
    scored = [
        (_shape_score(row, number, stats=stats, prior=prior), row.state.support[number], number)
        for number in stage61.NUMBER_UNIVERSE
    ]
    return tuple(number for _, _, number in sorted(scored, key=lambda item: (-item[0], -item[1], item[2]))[:count])


def _shape_score(
    row: stage61.Record,
    number: int,
    *,
    stats: Mapping[tuple[str, int], Sequence[int]],
    prior: float,
) -> float:
    total = 0.0
    for feature in _shape_features(row.temporal.previous_draw, number):
        hits, count = stats.get(feature, (0, 0))
        probability = (float(hits) + 50.0 * prior) / (float(count) + 50.0)
        total += math.log(max(probability, 1e-9))
    return total


def _shape_features(previous: Sequence[int] | frozenset[int], number: int) -> tuple[tuple[str, int], ...]:
    prev = set(previous)
    zone_count = sum(value in prev for value in EIGHT_ZONES[_zone_index(number)])
    return (
        ("repeat", int(number in prev)),
        ("diag_band1", int(any(abs(abs(number - value) - 1) <= 1 for value in prev))),
        ("diag_band2", int(any(abs(abs(number - value) - 2) <= 1 for value in prev))),
        ("near_r2", int(any(0 < abs(number - value) <= 2 for value in prev))),
        ("near_r4", int(any(0 < abs(number - value) <= 4 for value in prev))),
        ("cluster_r2", int(_in_cluster_band(previous, number, radius=2))),
        ("cluster_r3", int(_in_cluster_band(previous, number, radius=3))),
        ("zone_cluster", min(zone_count, 5)),
    )


def _shape_stats(history_rows: Sequence[stage61.Draw], *, end_index: int, window: int) -> tuple[dict[tuple[str, int], list[int]], float]:
    start = max(1, end_index - window)
    stats: dict[tuple[str, int], list[int]] = {}
    hits = 0
    total = 0
    for index in range(start, end_index):
        previous = history_rows[index - 1].numbers
        current = history_rows[index].numbers
        for number in stage61.NUMBER_UNIVERSE:
            label = int(number in current)
            hits += label
            total += 1
            for feature in _shape_features(previous, number):
                bucket = stats.setdefault(feature, [0, 0])
                bucket[0] += label
                bucket[1] += 1
    return stats, hits / total if total else 0.25


def _zone_candidates(
    index: int,
    row: stage61.Record,
    cache: SignalCache,
    *,
    window: int,
    top_per_zone: int,
) -> tuple[int, ...]:
    table = cache.anchor_table(index=index, window=window)
    values: list[int] = []
    for zone_index, zone in enumerate(EIGHT_ZONES):
        if sum(number in row.temporal.previous_draw for number in zone) <= 1:
            values.extend(int(item["number"]) for item in table.get(zone_index, [])[:top_per_zone])
    return _unique(values)


def _anchor_table(history_rows: Sequence[stage61.Draw], *, end_index: int, window: int) -> dict[int, list[dict[str, Any]]]:
    start = max(1, end_index - window)
    out: dict[int, list[dict[str, Any]]] = {}
    for zone_index, zone in enumerate(EIGHT_ZONES):
        counts = {number: 0 for number in zone}
        rebound = 0
        for index in range(start, end_index):
            previous = history_rows[index - 1].numbers
            current = history_rows[index].numbers
            if sum(number in previous for number in zone) <= 1 and sum(number in current for number in zone) >= 2:
                rebound += 1
                for number in zone:
                    counts[number] += int(number in current)
        out[zone_index] = _anchor_rows(counts, rebound)
    return out


def _anchor_rows(counts: Mapping[int, int], rebound: int) -> list[dict[str, Any]]:
    rows = []
    for number, count in counts.items():
        rate = (float(count) + 5.0 * 0.25) / (float(rebound) + 5.0) if rebound else 0.25
        rows.append({"number": number, "rate": round(rate, 6), "lift": round(rate / 0.25, 6)})
    return sorted(rows, key=lambda row: (-float(row["rate"]), int(row["number"])))


def _diagonal_band(row: stage61.Record, *, band: int, count: int) -> tuple[int, ...]:
    previous = row.temporal.previous_draw
    values = [
        number for number in stage61.NUMBER_UNIVERSE
        if any(0 < abs(number - value) <= band for value in previous)
    ]
    return tuple(sorted(values, key=lambda number: (-row.state.support[number], number))[:count])


def _near_band(row: stage61.Record, *, radius: int, count: int) -> tuple[int, ...]:
    previous = row.temporal.previous_draw
    values = [
        number for number in stage61.NUMBER_UNIVERSE
        if any(abs(number - value) <= radius for value in previous)
    ]
    return tuple(sorted(values, key=lambda number: (-row.state.support[number], number))[:count])


def _cluster_candidates(row: stage61.Record, *, radius: int, count: int) -> tuple[int, ...]:
    previous = sorted(row.temporal.previous_draw)
    values = [
        number for number in stage61.NUMBER_UNIVERSE
        if _in_cluster_band(previous, number, radius=radius)
    ]
    return tuple(sorted(values, key=lambda number: (-row.state.support[number], number))[:count])


def _in_cluster_band(previous: Sequence[int] | frozenset[int], number: int, *, radius: int) -> bool:
    return any(start <= number <= end for start, end in _cluster_bands(tuple(sorted(previous)), radius))


@lru_cache(maxsize=4096)
def _cluster_bands(previous: tuple[int, ...], radius: int) -> tuple[tuple[int, int], ...]:
    clusters = _clusters(previous, gap=radius)
    return tuple((start - radius, end + radius) for start, end, size in clusters if size >= 2)


def _clusters(values: Sequence[int], *, gap: int) -> list[tuple[int, int, int]]:
    if not values:
        return []
    clusters: list[tuple[int, int, int]] = []
    start = prev = int(values[0])
    size = 1
    for value in values[1:]:
        current = int(value)
        if current - prev <= gap:
            prev = current
            size += 1
            continue
        clusters.append((start, prev, size))
        start = prev = current
        size = 1
    clusters.append((start, prev, size))
    return clusters


def _signal_layer(records: Sequence[stage61.Record], selectors: Sequence[CandidateSelector], cache: SignalCache) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for selector in selectors:
        hits = [
            pool_hits(selector.build(cache.history_index(row.period), row, cache), row.actual)
            for row in records
        ]
        out[selector.name] = hit_summary(hits)
    return dict(sorted(out.items(), key=lambda item: (-item[1]["avg_hits"], item[0]))[:30])


def _pool_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    rows = {name: {"20": [], "30": [], "40": []} for name in plans}
    for name, plan_rows in plans.items():
        for row, plan in zip(records, plan_rows):
            for size in (20, 30, 40):
                rows[name][str(size)].append(pool_hits(plan.ranking[:size], row.actual))
    return {"full": _full_pool(rows), "split_validation": _pool_split(rows), "delta_vs_baseline": _pool_deltas(rows)}


def _full_pool(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    return {name: {size: hit_summary(hits) for size, hits in by_size.items()} for name, by_size in rows.items()}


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
        BuyStrategy("xuan5_fushi_top12", "xuan5", "fushi", lambda plan: fushi(plan.ranking[:12], k=5)),
        BuyStrategy("xuan5_wheel10_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:10], k=5, t=4)),
        BuyStrategy("xuan5_wheel12_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:12], k=5, t=4)),
    ]


def _buy_layer(
    records: Sequence[stage61.Record],
    plans: Mapping[str, Sequence[Plan]],
    strategies: Sequence[BuyStrategy],
    *,
    focus_plans: Sequence[str],
) -> dict[str, Any]:
    rows: dict[str, list[dict[str, Any]]] = {}
    ticket_cache: dict[tuple[str, tuple[int, ...]], list[tuple[int, ...]]] = {}
    for plan_name in focus_plans:
        plan_rows = plans[plan_name]
        for strategy in strategies:
            values = []
            for row, plan in zip(records, plan_rows):
                cache_key = (strategy.name, plan.ranking[:12])
                tickets = ticket_cache.get(cache_key)
                if tickets is None:
                    tickets = strategy.build(plan)
                    ticket_cache[cache_key] = tickets
                values.append(ticket_eval(tickets=tickets, actual=row.actual, play=strategy.play))
            rows[f"{plan_name}::{strategy.name}"] = values
    return {
        "evaluated_plans": list(focus_plans),
        "split_validation": _buy_split(rows),
        "top_by_test_roi": _top_by_test(rows),
    }


def _buy_focus_plan_names(pool_layer: Mapping[str, Any]) -> tuple[str, ...]:
    selected = {
        "baseline_positive",
        "shape_rich_w240_top10_after10",
        "cluster_r2_top10_after10",
        "combo_shape240_cluster_zone_top15_after10",
        "shape240_after10_minus_neg10",
    }
    by_size = pool_layer["split_validation"]["by_pool_size"]
    selected.update(str(row["selected"]) for row in by_size.values())
    return tuple(sorted(selected))


def _buy_split(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    split_index = int(len(next(iter(rows.values()))) * TRAIN_FRACTION)
    scored = []
    for key, values in rows.items():
        scored.append({"key": key, "train": bet_summary(values[:split_index]), "test": bet_summary(values[split_index:])})
    scored.sort(key=lambda row: (-float(row["train"]["roi"]), -float(row["train"]["hit4plus_rate"]), row["key"]))
    return {"train_periods": split_index, "test_periods": len(next(iter(rows.values()))) - split_index, "top_train": scored[:25]}


def _top_by_test(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    split_index = int(len(next(iter(rows.values()))) * TRAIN_FRACTION)
    summaries = [{"key": key, **bet_summary(values[split_index:])} for key, values in rows.items()]
    return sorted(summaries, key=lambda row: (-float(row["roi"]), -float(row["avg_best_hits"]), row["key"]))[:25]


def _forward(
    path: Path,
    history_rows: Sequence[stage61.Draw],
    selectors: Sequence[CandidateSelector],
    builders: Sequence[PlanBuilder],
    cache: SignalCache,
) -> dict[str, Any]:
    live = json.loads(path.read_text(encoding="utf-8"))
    row = _forward_record(live, history_rows)
    index = len(history_rows)
    plans = {builder.name: builder.build(index, row, cache) for builder in builders}
    selected = ("shape_rich_w240_top10", "cluster_r2_top10", "combo_shape240_cluster_zone_top15")
    selector_map = {selector.name: selector for selector in selectors}
    return {
        "target_period": row.period,
        "signals": {name: list(selector_map[name].build(index, row, cache)) for name in selected},
        "plans": {name: {"ranking_top30": list(plan.ranking[:30])} for name, plan in plans.items() if name in _forward_plan_names()},
    }


def _forward_record(live: Mapping[str, Any], history_rows: Sequence[stage61.Draw]) -> stage61.Record:
    top_k = tuple(live.get("top_k") or [])
    return stage61.Record(
        period=str(live.get("period")),
        actual=frozenset(),
        top_k=top_k,
        state=stage61._support_state(top_k),
        temporal=stage61._forward_context(history_rows),
    )


def _forward_plan_names() -> set[str]:
    return {"baseline_positive", "shape_rich_w240_top10_after10", "cluster_r2_top10_after10", "combo_shape240_cluster_zone_top15_after10", "shape240_after10_minus_neg10"}


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    candidates = {}
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        if row["selected"] != "baseline_positive" and float(row["delta_vs_baseline"]["mean_diff"]) > 0:
            candidates[size] = row["selected"]
    return {
        "production_allowed": False,
        "shadow_pool_candidates": candidates,
        "recommendation": "after_top10_shadow_pool_layer" if candidates else "not_promoted",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage65_shape_cluster_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage65_shape_cluster_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage65 - Shape Cluster Optimizer", "", f"- generated_at: `{payload['generated_at']}`"]
    lines += [f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})", ""]
    lines += ["## Pool Split", "", "| pool | selected | test avg | baseline avg | delta |", "|---|---|---:|---:|---:|"]
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        lines.append(f"| {size} | {row['selected']} | {row['test']['avg_hits']:.3f} | {row['baseline_test']['avg_hits']:.3f} | {row['delta_vs_baseline']['mean_diff']:+.3f} |")
    lines += ["", "## Top Signals", ""]
    for name, row in list(payload["signal_layer"].items())[:12]:
        lines.append(f"- `{name}` avg `{row['avg_hits']:.3f}`, ge4 `{row['ge4']}`, max `{row['max']}`")
    lines += ["", "## Top Buy Test ROI", ""]
    for row in payload["buy_layer"]["top_by_test_roi"][:10]:
        lines.append(f"- `{row['key']}` ROI `{row['roi']:.3f}`, hit4+ `{row['hit4plus_count']}`, avg `{row['avg_best_hits']:.3f}`")
    lines += ["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"]
    for name, values in payload["forward"]["signals"].items():
        lines.append(f"- `{name}`: `{_fmt(values)}`")
    return "\n".join(lines).rstrip() + "\n"


def _selector_by_name(selectors: Sequence[CandidateSelector], name: str) -> CandidateSelector:
    for selector in selectors:
        if selector.name == name:
            return selector
    raise ValueError(f"missing selector: {name}")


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


def _parse_args(argv: Sequence[str] | None = None) -> Stage65Config:
    parser = argparse.ArgumentParser(description="Stage65 shape cluster optimizer")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument("--live-forecast", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    return Stage65Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(_parse_args(argv))
    print("[stage65] pool split:")
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        print(f"  pool{size}: {row['selected']} delta={row['delta_vs_baseline']['mean_diff']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
