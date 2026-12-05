"""Stage68 - combine cluster events with episode lift."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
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
from co_data_mingpan.negative_pool_core import cluster_targets as stage66
from co_data_mingpan.negative_pool_core import episode_lift as stage67
from co_data_mingpan.negative_pool_core import records as stage61

TRAIN_FRACTION = 0.5
POOL_SIZES = (20, 30, 40)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v102_stage68_cluster_episode_combo_20260527"


@dataclass(frozen=True)
class Stage68Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class ComboSpec:
    name: str
    family: str
    window: int
    gap: int
    top_n: int


class ComboCache:
    def __init__(self, history_rows: Sequence[stage61.Draw], period_to_index: Mapping[str, int]) -> None:
        self.history_rows = tuple(history_rows)
        self.period_to_index = dict(period_to_index)
        self.episode_cache = stage67.EpisodeCache(history_rows, period_to_index)
        self.dbscan_cache = stage66.ClusterCache(history_rows, period_to_index)
        self._scores: dict[tuple[int, str], dict[int, float]] = {}

    def history_index(self, period: str) -> int:
        if period not in self.period_to_index:
            raise ValueError(f"period missing from history: {period}")
        return self.period_to_index[period]

    def scores(self, *, index: int, row: stage61.Record, spec: ComboSpec) -> dict[int, float]:
        key = (int(index), spec.name)
        if key not in self._scores:
            self._scores[key] = _scores_for_spec(row, spec, self, index=index)
        return self._scores[key]


def run(config: Stage68Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    cache = ComboCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    specs = _specs()
    plans = _plan_matrix(records, specs, cache)
    pool_layer = _pool_layer(records, plans)
    focus_plans = _focus_plans(pool_layer)
    payload = {
        "stage": "stage68_cluster_episode_combo",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "cluster_conditioned_episode_lift_can_improve_pair_lift_shadow_pools",
        "config": _config_payload(config, specs),
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "signal_layer": _signal_layer(records, specs, cache),
        "pool_layer": pool_layer,
        "buy_probe": _buy_probe(records, plans, focus_plans),
        "forward": _forward(config.live_forecast_path, history_rows, specs, cache, focus_plans),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _specs() -> tuple[ComboSpec, ...]:
    return (
        ComboSpec("pair_lift_w240", "pair_lift", 240, 2, 16),
        ComboSpec("cluster_event_gap1_w240", "cluster_event", 240, 1, 16),
        ComboSpec("cluster_event_gap2_w240", "cluster_event", 240, 2, 16),
        ComboSpec("cluster_event_gap3_w240", "cluster_event", 240, 3, 16),
        ComboSpec("pair_cluster_gap2_w240", "pair_cluster_mix", 240, 2, 16),
        ComboSpec("pair_cluster_gap3_w240", "pair_cluster_mix", 240, 3, 16),
        ComboSpec("pair_minus_dbscan_down2_w240", "pair_minus_dbscan", 240, 2, 16),
        ComboSpec("pair_minus_cluster_gap2_w240", "pair_minus_cluster", 240, 2, 16),
    )


def _config_payload(config: Stage68Config, specs: Sequence[ComboSpec]) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "integration": "after_top10_shadow_rank",
        "specs": [spec.__dict__ for spec in specs],
    }


def _plan_matrix(records: Sequence[stage61.Record], specs: Sequence[ComboSpec], cache: ComboCache) -> dict[str, list[Plan]]:
    rows = {"baseline_positive": [_baseline_plan(row) for row in records]}
    for spec in specs:
        rows[f"{spec.name}_after10"] = [_combo_plan(row, spec, cache) for row in records]
    return rows


def _baseline_plan(row: stage61.Record) -> Plan:
    ranking = complete_ranking(row.state.positive)
    return Plan("baseline_positive", "baseline", ranking, ranking[:40], ())


def _combo_plan(row: stage61.Record, spec: ComboSpec, cache: ComboCache) -> Plan:
    candidates = _ranked_candidates(row, spec, cache)
    prefix = tuple(row.state.positive[:10])
    blocked = _blocked_candidates(row, spec, cache)
    added = tuple(number for number in candidates if number not in set(prefix) | blocked)
    tail = tuple(number for number in row.state.positive[10:] if number not in set(added) | blocked)
    ranking = complete_ranking(prefix + added + tail)
    return Plan(spec.name, spec.family, ranking, ranking[:40], tuple(sorted(blocked)))


def _ranked_candidates(row: stage61.Record, spec: ComboSpec, cache: ComboCache) -> tuple[int, ...]:
    scores = cache.scores(index=cache.history_index(row.period), row=row, spec=spec)
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores.get(number, 0.0), -row.state.support[number], number))
    return tuple(ranked[: spec.top_n])


def _blocked_candidates(row: stage61.Record, spec: ComboSpec, cache: ComboCache) -> set[int]:
    if spec.family == "pair_minus_dbscan":
        dbscan_spec = stage66.DbscanSpec("dbscan_down2", 30, 8.0, 1.00, 1.05, 3, -2.0, 3, 16, 3.0)
        return set(stage66._ranked_candidates(row, dbscan_spec, cache.dbscan_cache, limit=16)) - set(row.state.positive[:10])
    if spec.family == "pair_minus_cluster":
        cluster_spec = ComboSpec("cluster_event_gap2_w240", "cluster_event", spec.window, spec.gap, spec.top_n)
        return set(_ranked_candidates(row, cluster_spec, cache)) - set(row.state.positive[:10])
    return set()


def _scores_for_spec(row: stage61.Record, spec: ComboSpec, cache: ComboCache, *, index: int) -> dict[int, float]:
    if spec.family == "pair_lift":
        return _pair_scores(row, spec, cache, index=index)
    if spec.family == "cluster_event":
        return _cluster_event_scores(cache.history_rows, index=index, previous=row.temporal.previous_draw, window=spec.window, gap=spec.gap)
    if spec.family == "pair_cluster_mix":
        pair = _pair_scores(row, spec, cache, index=index)
        cluster = _cluster_event_scores(cache.history_rows, index=index, previous=row.temporal.previous_draw, window=spec.window, gap=spec.gap)
        return _mix_scores(pair, cluster, cluster_weight=0.5)
    if spec.family in {"pair_minus_dbscan", "pair_minus_cluster"}:
        return _pair_scores(row, spec, cache, index=index)
    raise ValueError(f"unknown combo family: {spec.family}")


def _pair_scores(row: stage61.Record, spec: ComboSpec, cache: ComboCache, *, index: int) -> dict[int, float]:
    pair_spec = stage67.EpisodeSpec(f"pair_lift_w{spec.window}", "pair_lift", spec.window, spec.top_n)
    return cache.episode_cache.scores(index=index, row=row, spec=pair_spec)


def _cluster_event_scores(
    history_rows: Sequence[stage61.Draw],
    *,
    index: int,
    previous: frozenset[int],
    window: int,
    gap: int,
) -> dict[int, float]:
    start = max(1, index - window)
    event_hits: dict[tuple[str, int], int] = {}
    event_total: dict[str, int] = {}
    base_hits = {number: 0 for number in stage61.NUMBER_UNIVERSE}
    periods = 0
    for cursor in range(start, index):
        events = _cluster_events(history_rows[cursor - 1].numbers, gap=gap)
        current = history_rows[cursor].numbers
        periods += 1
        for number in current:
            base_hits[number] += 1
        for event in events:
            event_total[event] = event_total.get(event, 0) + 1
            for target in current:
                event_hits[(event, target)] = event_hits.get((event, target), 0) + 1
    return _event_scores(_cluster_events(previous, gap=gap), event_hits, event_total, base_hits, periods)


def _event_scores(
    events: Sequence[str],
    event_hits: Mapping[tuple[str, int], int],
    event_total: Mapping[str, int],
    base_hits: Mapping[int, int],
    periods: int,
) -> dict[int, float]:
    scores = {}
    for target in stage61.NUMBER_UNIVERSE:
        base_prob = _smoothed_prob(base_hits[target], periods, 0.25)
        score = 0.0
        for event in events:
            conditional = _smoothed_prob(event_hits.get((event, target), 0), event_total.get(event, 0), base_prob)
            score += math.log(max(conditional / max(base_prob, 1e-9), 1e-9))
        scores[target] = score
    return scores


def _cluster_events(numbers: frozenset[int], *, gap: int) -> tuple[str, ...]:
    clusters = _clusters(sorted(numbers), gap=gap)
    events = []
    for start, end, size in clusters:
        if size < 2:
            continue
        center_zone = (int(round((start + end) / 2.0)) - 1) // 20
        width_bucket = "narrow" if end - start <= 3 else "wide"
        size_bucket = "pair" if size == 2 else "group"
        events.append(f"g{gap}_z{center_zone}_{size_bucket}_{width_bucket}")
    return tuple(events)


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


def _mix_scores(first: Mapping[int, float], second: Mapping[int, float], *, cluster_weight: float) -> dict[int, float]:
    first_norm = _rank_norm(first)
    second_norm = _rank_norm(second)
    return {number: first_norm[number] + cluster_weight * second_norm[number] for number in stage61.NUMBER_UNIVERSE}


def _rank_norm(scores: Mapping[int, float]) -> dict[int, float]:
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores.get(number, 0.0), number))
    total = max(1, len(ranked) - 1)
    return {number: 1.0 - index / total for index, number in enumerate(ranked)}


def _smoothed_prob(hits: int, total: int, prior: float) -> float:
    return (float(hits) + 5.0 * float(prior)) / (float(total) + 5.0) if total else float(prior)


def _signal_layer(records: Sequence[stage61.Record], specs: Sequence[ComboSpec], cache: ComboCache) -> dict[str, Any]:
    rows = []
    for spec in specs:
        hits = [pool_hits(_ranked_candidates(row, spec, cache)[:10], row.actual) for row in records]
        rows.append({"name": spec.name, "family": spec.family, "hits": hit_summary(hits)})
    rows.sort(key=lambda row: (-float(row["hits"]["avg_hits"]), row["name"]))
    return {"top": rows, "split": _signal_split(records, specs, cache)}


def _signal_split(records: Sequence[stage61.Record], specs: Sequence[ComboSpec], cache: ComboCache) -> dict[str, Any]:
    split = int(len(records) * TRAIN_FRACTION)
    by_spec = {spec.name: [pool_hits(_ranked_candidates(row, spec, cache)[:10], row.actual) for row in records] for spec in specs}
    best = max(specs, key=lambda spec: stage61._mean(by_spec[spec.name][:split]))
    return {"selected": best.name, "train": hit_summary(by_spec[best.name][:split]), "test": hit_summary(by_spec[best.name][split:])}


def _pool_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    rows = {name: {str(size): [] for size in POOL_SIZES} for name in plans}
    for name, plan_rows in plans.items():
        for row, plan in zip(records, plan_rows):
            for size in POOL_SIZES:
                rows[name][str(size)].append(pool_hits(plan.ranking[:size], row.actual))
    return {"full": _full_pool(rows), "split_validation": _pool_split(rows), "delta_vs_baseline": _pool_deltas(rows)}


def _full_pool(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    return {name: {size: hit_summary(hits) for size, hits in values.items()} for name, values in rows.items()}


def _pool_split(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    split = int(len(next(iter(next(iter(rows.values())).values()))) * TRAIN_FRACTION)
    out: dict[str, Any] = {"train_periods": split, "by_pool_size": {}}
    for size in tuple(str(value) for value in POOL_SIZES):
        best = max(rows, key=lambda name: stage61._mean(rows[name][size][:split]))
        selected = rows[best][size][split:]
        baseline = rows["baseline_positive"][size][split:]
        out["by_pool_size"][size] = {
            "selected": best,
            "test": hit_summary(selected),
            "baseline_test": hit_summary(baseline),
            "delta_vs_baseline": stage61._delta(selected, baseline),
        }
    return out


def _pool_deltas(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    return {
        name: {size: stage61._delta(hits, rows["baseline_positive"][size]) for size, hits in values.items()}
        for name, values in rows.items()
        if name != "baseline_positive"
    }


def _focus_plans(pool_layer: Mapping[str, Any]) -> tuple[str, ...]:
    names = {"baseline_positive", "pair_lift_w240_after10"}
    for row in pool_layer["split_validation"]["by_pool_size"].values():
        names.add(str(row["selected"]))
    for row in _top_pool_deltas(pool_layer["delta_vs_baseline"])[:2]:
        names.add(row["name"])
    return tuple(sorted(names))


def _buy_probe(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]], focus_plans: Sequence[str]) -> dict[str, Any]:
    strategies = (
        BuyStrategy("xuan5_fushi_top12", "xuan5", "fushi", lambda plan: fushi(plan.ranking[:12], k=5)),
        BuyStrategy("xuan5_wheel12_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:12], k=5, t=4)),
    )
    rows = {}
    for plan_name in focus_plans:
        for strategy in strategies:
            key = f"{plan_name}::{strategy.name}"
            rows[key] = [ticket_eval(tickets=strategy.build(plan), actual=row.actual, play=strategy.play) for row, plan in zip(records, plans[plan_name])]
    split = int(len(records) * TRAIN_FRACTION)
    scored = [{"key": key, "test": bet_summary(values[split:])} for key, values in rows.items()]
    scored.sort(key=lambda row: (-float(row["test"]["roi"]), -float(row["test"]["avg_best_hits"]), row["key"]))
    return {"evaluated_plans": list(focus_plans), "top_test_roi": scored}


def _forward(
    live_path: Path,
    history_rows: Sequence[stage61.Draw],
    specs: Sequence[ComboSpec],
    cache: ComboCache,
    focus_plans: Sequence[str],
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = _forward_record(live, history_rows)
    index = len(history_rows)
    selected = _forward_specs(specs, focus_plans)
    return {
        "target_period": row.period,
        "combo_candidates": {spec.name: list(_ranked_forward(row, spec, cache, index)) for spec in selected},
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


def _forward_specs(specs: Sequence[ComboSpec], focus_plans: Sequence[str]) -> tuple[ComboSpec, ...]:
    names = {name.replace("_after10", "") for name in focus_plans if name != "baseline_positive"}
    selected = [spec for spec in specs if spec.name in names]
    return tuple(selected[:4] or specs[:4])


def _ranked_forward(row: stage61.Record, spec: ComboSpec, cache: ComboCache, index: int) -> tuple[int, ...]:
    scores = _scores_for_spec(row, spec, cache, index=index)
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores.get(number, 0.0), -row.state.support[number], number))
    return tuple(ranked[: spec.top_n])


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    selected = {}
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        if float(row["delta_vs_baseline"]["mean_diff"]) > 0:
            selected[size] = row["selected"]
    return {
        "production_allowed": False,
        "shadow_pool_candidates": selected,
        "recommendation": "cluster_combo_must_beat_pair_lift_w240_before_mainline_use",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage68_cluster_episode_combo_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage68_cluster_episode_combo_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage68 - Cluster Episode Combo",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        "",
        "## Signal Split",
        "",
        f"- selected: `{payload['signal_layer']['split']['selected']}`",
        f"- test avg: `{payload['signal_layer']['split']['test']['avg_hits']:.3f}`",
        "",
        "## Pool Split",
        "",
        "| pool | selected | test avg | baseline avg | delta |",
        "|---|---|---:|---:|---:|",
    ]
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        delta = float(row["delta_vs_baseline"]["mean_diff"])
        lines.append(f"| {size} | {row['selected']} | {row['test']['avg_hits']:.3f} | {row['baseline_test']['avg_hits']:.3f} | {delta:+.3f} |")
    lines.extend(["", "## Top Signals", ""])
    for row in payload["signal_layer"]["top"][:10]:
        lines.append(f"- `{row['name']}` avg `{row['hits']['avg_hits']:.3f}`, ge4 `{row['hits']['ge4']}`, max `{row['hits']['max']}`")
    lines.extend(["", "## Top Full Pool Deltas", ""])
    for row in _top_pool_deltas(payload["pool_layer"]["delta_vs_baseline"])[:10]:
        lines.append(f"- `{row['key']}` delta `{row['delta']:+.3f}`, left `{row['left_better']}`, right `{row['right_better']}`")
    lines.extend(["", "## Buy Probe", ""])
    for row in payload["buy_probe"]["top_test_roi"][:8]:
        test = row["test"]
        lines.append(f"- `{row['key']}` ROI `{test['roi']:.3f}`, avg `{test['avg_best_hits']:.3f}`, hit4+ `{test['hit4plus_count']}`")
    lines.extend(["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"])
    for name, values in payload["forward"]["combo_candidates"].items():
        lines.append(f"- `{name}`: `{_fmt(values)}`")
    return "\n".join(lines) + "\n"


def _top_pool_deltas(rows: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for name, by_size in rows.items():
        for size, delta in by_size.items():
            out.append({
                "name": name,
                "key": f"{name}::pool{size}",
                "delta": float(delta["mean_diff"]),
                "left_better": int(delta["left_better"]),
                "right_better": int(delta["right_better"]),
            })
    return sorted(out, key=lambda row: (-row["delta"], row["key"]))


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def _parse_args(argv: Sequence[str] | None = None) -> Stage68Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "predict" / "keno8_predict_data.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument("--live-forecast", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    return Stage68Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage68] pool split:")
    for size, row in result["pool_layer"]["split_validation"]["by_pool_size"].items():
        delta = float(row["delta_vs_baseline"]["mean_diff"])
        print(f"  pool{size}: {row['selected']} delta={delta:+.3f}")
