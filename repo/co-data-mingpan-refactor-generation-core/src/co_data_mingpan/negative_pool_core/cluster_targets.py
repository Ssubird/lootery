"""Stage66 - DBSCAN target clusters in period-number space."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.cluster import DBSCAN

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
from co_data_mingpan.negative_pool_core import records as stage61

TRAIN_FRACTION = 0.5
POOL_SIZES = (20, 30, 40)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v100_stage66_dbscan_clusters_20260527"


@dataclass(frozen=True)
class Stage66Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class DbscanSpec:
    name: str
    window: int
    time_scale: float
    number_scale: float
    eps: float
    min_samples: int
    slope: float
    band: int
    recency: int
    max_span: float


@dataclass(frozen=True)
class HitPoint:
    age: int
    number: int


class ClusterCache:
    def __init__(self, history_rows: Sequence[stage61.Draw], period_to_index: Mapping[str, int]) -> None:
        self.history_rows = tuple(history_rows)
        self.period_to_index = dict(period_to_index)
        self._items: dict[tuple[int, str], tuple[dict[int, float], dict[str, Any]]] = {}

    def history_index(self, period: str) -> int:
        if period not in self.period_to_index:
            raise ValueError(f"period missing from history: {period}")
        return self.period_to_index[period]

    def score(self, *, index: int, spec: DbscanSpec) -> tuple[dict[int, float], dict[str, Any]]:
        key = (int(index), spec.name)
        if key not in self._items:
            self._items[key] = _dbscan_scores(self.history_rows, end_index=index, spec=spec)
        return self._items[key]


def run(config: Stage66Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    index_map = {row.period: index for index, row in enumerate(history_rows)}
    cache = ClusterCache(history_rows, index_map)
    specs = _specs()
    plans = _plan_matrix(records, specs, cache)
    pool_layer = _pool_layer(records, plans)
    focus_plans = _focus_plans(pool_layer)
    payload = {
        "stage": "stage66_dbscan_cluster_targets",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "dbscan_active_clusters_can_find_next-period_shape_targets",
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


def _specs() -> tuple[DbscanSpec, ...]:
    specs = []
    for window in (30, 60):
        specs.append(DbscanSpec(f"dbscan_w{window}_vertical", window, 6.0, 0.75, 1.05, 3, 0.0, 2, min(14, window), 2.5))
        specs.append(DbscanSpec(f"dbscan_w{window}_diag_up1", window, 6.0, 0.75, 1.05, 3, 1.0, 2, min(14, window), 2.5))
        specs.append(DbscanSpec(f"dbscan_w{window}_diag_down1", window, 6.0, 0.75, 1.05, 3, -1.0, 2, min(14, window), 2.5))
        specs.append(DbscanSpec(f"dbscan_w{window}_diag_up2", window, 8.0, 1.00, 1.05, 3, 2.0, 3, min(16, window), 3.0))
        specs.append(DbscanSpec(f"dbscan_w{window}_diag_down2", window, 8.0, 1.00, 1.05, 3, -2.0, 3, min(16, window), 3.0))
    return tuple(specs)


def _config_payload(config: Stage66Config, specs: Sequence[DbscanSpec]) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "integration": "after_top10_shadow_rank",
        "specs": [spec.__dict__ for spec in specs],
    }


def _plan_matrix(
    records: Sequence[stage61.Record],
    specs: Sequence[DbscanSpec],
    cache: ClusterCache,
) -> dict[str, list[Plan]]:
    rows = {"baseline_positive": [_baseline_plan(row) for row in records]}
    for spec in specs:
        rows[f"{spec.name}_after10"] = [_cluster_plan(row, spec, cache) for row in records]
        rows[f"{spec.name}_exclude_after10"] = [_exclude_plan(row, spec, cache) for row in records]
    return rows


def _baseline_plan(row: stage61.Record) -> Plan:
    ranking = complete_ranking(row.state.positive)
    return Plan("baseline_positive", "baseline", ranking, ranking[:40], ())


def _cluster_plan(row: stage61.Record, spec: DbscanSpec, cache: ClusterCache) -> Plan:
    candidates = _ranked_candidates(row, spec, cache, limit=16)
    prefix = tuple(row.state.positive[:10])
    added = tuple(number for number in candidates if number not in set(prefix))
    tail = tuple(number for number in row.state.positive[10:] if number not in set(added))
    ranking = complete_ranking(prefix + added + tail)
    return Plan(spec.name, "dbscan_after10", ranking, ranking[:40], ())


def _exclude_plan(row: stage61.Record, spec: DbscanSpec, cache: ClusterCache) -> Plan:
    prefix = tuple(row.state.positive[:10])
    blocked = set(_ranked_candidates(row, spec, cache, limit=16)) - set(prefix)
    tail = tuple(number for number in row.state.positive[10:] if number not in blocked)
    ranking = complete_ranking(prefix + tail)
    return Plan(spec.name, "dbscan_exclude_after10", ranking, ranking[:40], tuple(sorted(blocked)))


def _ranked_candidates(
    row: stage61.Record,
    spec: DbscanSpec,
    cache: ClusterCache,
    *,
    limit: int,
) -> tuple[int, ...]:
    scores, _ = cache.score(index=cache.history_index(row.period), spec=spec)
    ranked = sorted(
        stage61.NUMBER_UNIVERSE,
        key=lambda number: (-scores.get(number, 0.0), -row.state.support[number], number),
    )
    return tuple(ranked[:limit])


def _dbscan_scores(
    history_rows: Sequence[stage61.Draw],
    *,
    end_index: int,
    spec: DbscanSpec,
) -> tuple[dict[int, float], dict[str, Any]]:
    points = _hit_points(history_rows, end_index=end_index, spec=spec)
    if len(points) < spec.min_samples:
        return {}, {"cluster_count": 0, "noise_ratio": 1.0, "point_count": len(points)}
    coords = np.array([
        [point.age / spec.time_scale, _residual(point, spec) / spec.number_scale]
        for point in points
    ])
    labels = DBSCAN(eps=spec.eps, min_samples=spec.min_samples, metric="euclidean").fit_predict(coords)
    groups = _cluster_groups(points, labels)
    scores: dict[int, float] = {}
    for cluster in groups.values():
        _add_cluster_scores(scores, cluster, spec)
    noise_ratio = float(np.mean(labels == -1)) if len(labels) else 1.0
    diagnostics = {"cluster_count": len(groups), "noise_ratio": round(noise_ratio, 6), "point_count": len(points)}
    return scores, diagnostics


def _hit_points(history_rows: Sequence[stage61.Draw], *, end_index: int, spec: DbscanSpec) -> list[HitPoint]:
    start = max(0, end_index - spec.window)
    points = []
    for index in range(start, end_index):
        age = index - end_index
        points.extend(HitPoint(age=age, number=number) for number in history_rows[index].numbers)
    return points


def _cluster_groups(points: Sequence[HitPoint], labels: np.ndarray) -> dict[int, list[HitPoint]]:
    groups: dict[int, list[HitPoint]] = {}
    for point, raw_label in zip(points, labels):
        label = int(raw_label)
        if label == -1:
            continue
        groups.setdefault(label, []).append(point)
    return groups


def _add_cluster_scores(scores: dict[int, float], cluster: Sequence[HitPoint], spec: DbscanSpec) -> None:
    latest_age = max(point.age for point in cluster)
    if latest_age < -spec.recency:
        return
    if _residual_span(cluster, spec) > spec.max_span:
        return
    projection = _project_number(cluster)
    weight = _cluster_weight(cluster, spec)
    for number in _number_band(projection, spec.band):
        scores[number] = scores.get(number, 0.0) + weight / (1.0 + abs(number - projection))
    for number in _edge_band(cluster, spec):
        scores[number] = scores.get(number, 0.0) + weight * 0.25


def _project_number(cluster: Sequence[HitPoint]) -> float:
    ages = np.array([point.age for point in cluster], dtype=float)
    numbers = np.array([point.number for point in cluster], dtype=float)
    if len(set(int(age) for age in ages)) < 2:
        return float(np.mean(numbers))
    slope, intercept = np.polyfit(ages, numbers, 1)
    if abs(float(slope)) > 4.0:
        return float(np.mean(numbers))
    return float(intercept)


def _cluster_weight(cluster: Sequence[HitPoint], spec: DbscanSpec) -> float:
    ages = [point.age for point in cluster]
    time_span = max(ages) - min(ages) + 1
    number_span = _residual_span(cluster, spec) + 1.0
    recency = 1.0 / (1.0 + abs(max(ages)))
    density = len(cluster) / math.sqrt(float(time_span * number_span))
    return density * recency


def _residual(point: HitPoint, spec: DbscanSpec) -> float:
    return float(point.number) - spec.slope * float(point.age)


def _residual_span(cluster: Sequence[HitPoint], spec: DbscanSpec) -> float:
    residuals = [_residual(point, spec) for point in cluster]
    return max(residuals) - min(residuals)


def _number_band(center: float, band: int) -> tuple[int, ...]:
    middle = int(round(center))
    return tuple(number for number in range(middle - band, middle + band + 1) if 1 <= number <= 80)


def _edge_band(cluster: Sequence[HitPoint], spec: DbscanSpec) -> tuple[int, ...]:
    latest_age = max(point.age for point in cluster)
    recent = [point.number for point in cluster if point.age >= latest_age - 3]
    if not recent or max(recent) - min(recent) > spec.max_span:
        return ()
    return tuple(number for number in range(min(recent) - spec.band, max(recent) + spec.band + 1) if 1 <= number <= 80)


def _signal_layer(records: Sequence[stage61.Record], specs: Sequence[DbscanSpec], cache: ClusterCache) -> dict[str, Any]:
    rows = []
    for spec in specs:
        hits, clusters, noise = [], [], []
        for row in records:
            candidates = _ranked_candidates(row, spec, cache, limit=10)
            _, diagnostics = cache.score(index=cache.history_index(row.period), spec=spec)
            hits.append(pool_hits(candidates, row.actual))
            clusters.append(diagnostics["cluster_count"])
            noise.append(diagnostics["noise_ratio"])
        rows.append({"name": spec.name, "hits": hit_summary(hits), "clusters": _mean(clusters), "noise": _mean(noise)})
    rows.sort(key=lambda row: (-float(row["hits"]["avg_hits"]), row["name"]))
    return {"top": rows, "split": _signal_split(records, specs, cache)}


def _signal_split(records: Sequence[stage61.Record], specs: Sequence[DbscanSpec], cache: ClusterCache) -> dict[str, Any]:
    split = int(len(records) * TRAIN_FRACTION)
    by_spec = {spec.name: [_signal_hit(row, spec, cache) for row in records] for spec in specs}
    best = max(specs, key=lambda spec: stage61._mean(by_spec[spec.name][:split]))
    return {
        "selected": best.name,
        "train": hit_summary(by_spec[best.name][:split]),
        "test": hit_summary(by_spec[best.name][split:]),
    }


def _signal_hit(row: stage61.Record, spec: DbscanSpec, cache: ClusterCache) -> int:
    return pool_hits(_ranked_candidates(row, spec, cache, limit=10), row.actual)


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
    names = {"baseline_positive"}
    for row in pool_layer["split_validation"]["by_pool_size"].values():
        names.add(str(row["selected"]))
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
    specs: Sequence[DbscanSpec],
    cache: ClusterCache,
    focus_plans: Sequence[str],
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = _forward_record(live, history_rows)
    index = len(history_rows)
    selected = _forward_specs(specs, focus_plans)
    return {
        "target_period": row.period,
        "dbscan_candidates": {spec.name: list(_ranked_forward(row, spec, cache, index)) for spec in selected},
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


def _forward_specs(specs: Sequence[DbscanSpec], focus_plans: Sequence[str]) -> tuple[DbscanSpec, ...]:
    names = {_spec_name_from_plan(name) for name in focus_plans if name != "baseline_positive"}
    selected = [spec for spec in specs if spec.name in names]
    return tuple(selected[:4] or specs[:4])


def _spec_name_from_plan(plan_name: str) -> str:
    return plan_name.replace("_exclude_after10", "").replace("_after10", "")


def _ranked_forward(row: stage61.Record, spec: DbscanSpec, cache: ClusterCache, index: int) -> tuple[int, ...]:
    scores, _ = cache.score(index=index, spec=spec)
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores.get(number, 0.0), -row.state.support[number], number))
    return tuple(ranked[:16])


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    selected = {}
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        if float(row["delta_vs_baseline"]["mean_diff"]) > 0:
            selected[size] = row["selected"]
    return {
        "production_allowed": False,
        "shadow_pool_candidates": selected,
        "recommendation": "keep_as_research_shadow_layer_until_rolling_validation",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage66_dbscan_cluster_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage66_dbscan_cluster_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage66 - DBSCAN Cluster Targets",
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
    lines.extend(["", "## Top DBSCAN Specs", ""])
    for row in payload["signal_layer"]["top"][:10]:
        lines.append(f"- `{row['name']}` avg `{row['hits']['avg_hits']:.3f}`, clusters `{row['clusters']:.3f}`, noise `{row['noise']:.3f}`")
    lines.extend(["", "## Top Full Pool Deltas", ""])
    for row in _top_pool_deltas(payload["pool_layer"]["delta_vs_baseline"])[:10]:
        lines.append(f"- `{row['key']}` delta `{row['delta']:+.3f}`, left `{row['left_better']}`, right `{row['right_better']}`")
    lines.extend(["", "## Buy Probe", ""])
    for row in payload["buy_probe"]["top_test_roi"][:8]:
        test = row["test"]
        lines.append(f"- `{row['key']}` ROI `{test['roi']:.3f}`, avg `{test['avg_best_hits']:.3f}`, hit4+ `{test['hit4plus_count']}`")
    lines.extend(["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"])
    for name, values in payload["forward"]["dbscan_candidates"].items():
        lines.append(f"- `{name}`: `{_fmt(values)}`")
    return "\n".join(lines) + "\n"


def _mean(values: Sequence[float]) -> float:
    return round(sum(float(value) for value in values) / len(values), 6) if values else 0.0


def _top_pool_deltas(rows: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for name, by_size in rows.items():
        for size, delta in by_size.items():
            out.append({
                "key": f"{name}::pool{size}",
                "delta": float(delta["mean_diff"]),
                "left_better": int(delta["left_better"]),
                "right_better": int(delta["right_better"]),
            })
    return sorted(out, key=lambda row: (-row["delta"], row["key"]))


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def _parse_args(argv: Sequence[str] | None = None) -> Stage66Config:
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
    return Stage66Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage66] pool split:")
    for size, row in result["pool_layer"]["split_validation"]["by_pool_size"].items():
        delta = float(row["delta_vs_baseline"]["mean_diff"])
        print(f"  pool{size}: {row['selected']} delta={delta:+.3f}")
