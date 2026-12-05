"""Stage69 - organic fusion of pair, cluster, and negative hotspots."""

from __future__ import annotations

import argparse
import json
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
from co_data_mingpan.negative_pool_core import cluster_episode as stage68
from co_data_mingpan.negative_pool_core import cluster_targets as stage66
from co_data_mingpan.negative_pool_core import records as stage61

TRAIN_FRACTION = 0.5
POOL_SIZES = (20, 30, 40)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v103_stage69_organic_signal_fusion_20260527"


@dataclass(frozen=True)
class Stage69Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class OrganicSpec:
    name: str
    base: float
    pair: float
    cluster: float
    dbscan_penalty: float
    cluster_penalty: float
    top_n: int


class OrganicCache:
    def __init__(self, history_rows: Sequence[stage61.Draw], period_to_index: Mapping[str, int]) -> None:
        self.history_rows = tuple(history_rows)
        self.period_to_index = dict(period_to_index)
        self.combo_cache = stage68.ComboCache(history_rows, period_to_index)
        self._feature_cache: dict[tuple[int, str], dict[str, dict[int, float]]] = {}

    def history_index(self, period: str) -> int:
        if period not in self.period_to_index:
            raise ValueError(f"period missing from history: {period}")
        return self.period_to_index[period]

    def features(self, *, index: int, row: stage61.Record) -> dict[str, dict[int, float]]:
        key = (int(index), row.period)
        if key not in self._feature_cache:
            self._feature_cache[key] = _feature_maps(row, self, index=index)
        return self._feature_cache[key]


def run(config: Stage69Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    cache = OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    specs = _specs()
    plans = _plan_matrix(records, specs, cache)
    pool_layer = _pool_layer(records, plans)
    focus_plans = _focus_plans(pool_layer)
    payload = {
        "stage": "stage69_organic_signal_fusion",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "soft_fusion_should_beat_parallel_cluster_episode_branches",
        "config": _config_payload(config, specs),
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "pool_layer": pool_layer,
        "buy_probe": _buy_probe(records, plans, focus_plans),
        "forward": _forward(config.live_forecast_path, history_rows, specs, cache, focus_plans),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _specs() -> tuple[OrganicSpec, ...]:
    return (
        OrganicSpec("organic_pair", 0.15, 1.00, 0.00, 0.00, 0.00, 16),
        OrganicSpec("organic_pair_cluster25", 0.15, 1.00, 0.25, 0.00, 0.00, 16),
        OrganicSpec("organic_pair_cluster50", 0.15, 1.00, 0.50, 0.00, 0.00, 16),
        OrganicSpec("organic_pair_dbscan35", 0.15, 1.00, 0.00, 0.35, 0.00, 16),
        OrganicSpec("organic_pair_dbscan60", 0.15, 1.00, 0.00, 0.60, 0.00, 16),
        OrganicSpec("organic_pair_dbscan100", 0.15, 1.00, 0.00, 1.00, 0.00, 16),
        OrganicSpec("organic_pair_dbscan140", 0.15, 1.00, 0.00, 1.40, 0.00, 16),
        OrganicSpec("organic_pair_cluster25_dbscan35", 0.15, 1.00, 0.25, 0.35, 0.00, 16),
        OrganicSpec("organic_pair_cluster50_dbscan35", 0.15, 1.00, 0.50, 0.35, 0.00, 16),
        OrganicSpec("organic_pair_cluster25_both35", 0.15, 1.00, 0.25, 0.35, 0.35, 16),
        OrganicSpec("organic_balanced", 0.20, 0.90, 0.45, 0.30, 0.20, 16),
        OrganicSpec("organic_cluster_guard", 0.15, 1.00, 0.15, 0.25, 0.55, 16),
    )


def _config_payload(config: Stage69Config, specs: Sequence[OrganicSpec]) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "integration": "soft_fusion_after_top10",
        "specs": [spec.__dict__ for spec in specs],
    }


def _plan_matrix(records: Sequence[stage61.Record], specs: Sequence[OrganicSpec], cache: OrganicCache) -> dict[str, list[Plan]]:
    rows = {"baseline_positive": [_baseline_plan(row) for row in records]}
    for spec in specs:
        rows[f"{spec.name}_after10"] = [_organic_plan(row, spec, cache) for row in records]
    return rows


def _baseline_plan(row: stage61.Record) -> Plan:
    ranking = complete_ranking(row.state.positive)
    return Plan("baseline_positive", "baseline", ranking, ranking[:40], ())


def _organic_plan(row: stage61.Record, spec: OrganicSpec, cache: OrganicCache) -> Plan:
    candidates = _ranked_candidates(row, spec, cache)
    prefix = tuple(row.state.positive[:10])
    added = tuple(number for number in candidates if number not in set(prefix))
    tail = tuple(number for number in row.state.positive[10:] if number not in set(added))
    ranking = complete_ranking(prefix + added + tail)
    return Plan(spec.name, "organic_soft_fusion", ranking, ranking[:40], ())


def _ranked_candidates(row: stage61.Record, spec: OrganicSpec, cache: OrganicCache) -> tuple[int, ...]:
    index = cache.history_index(row.period)
    scores = _organic_scores(row, spec, cache, index=index)
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores[number], -row.state.support[number], number))
    return tuple(ranked[: spec.top_n])


def _organic_scores(row: stage61.Record, spec: OrganicSpec, cache: OrganicCache, *, index: int) -> dict[int, float]:
    features = cache.features(index=index, row=row)
    return {
        number: (
            spec.base * features["base"][number]
            + spec.pair * features["pair"][number]
            + spec.cluster * features["cluster"][number]
            - spec.dbscan_penalty * features["dbscan_hot"][number]
            - spec.cluster_penalty * features["cluster_hot"][number]
        )
        for number in stage61.NUMBER_UNIVERSE
    }


def _feature_maps(row: stage61.Record, cache: OrganicCache, *, index: int) -> dict[str, dict[int, float]]:
    pair_spec = stage68.ComboSpec("pair_lift_w240", "pair_lift", 240, 2, 16)
    cluster_spec = stage68.ComboSpec("cluster_event_gap3_w240", "cluster_event", 240, 3, 16)
    dbscan_spec = stage66.DbscanSpec("dbscan_down2", 30, 8.0, 1.00, 1.05, 3, -2.0, 3, 16, 3.0)
    pair = stage68._pair_scores(row, pair_spec, cache.combo_cache, index=index)
    cluster = stage68._cluster_event_scores(cache.history_rows, index=index, previous=row.temporal.previous_draw, window=240, gap=3)
    dbscan_scores, _ = cache.combo_cache.dbscan_cache.score(index=index, spec=dbscan_spec)
    dbscan_candidates = _ranked_dbscan_hot(row, dbscan_scores, top_n=16)
    cluster_candidates = _ranked_from_scores(cluster, top_n=16)
    return {
        "base": _ranking_norm(row.state.positive),
        "pair": _score_norm(pair),
        "cluster": _score_norm(cluster),
        "dbscan_hot": _candidate_penalty(dbscan_candidates),
        "cluster_hot": _candidate_penalty(cluster_candidates),
    }


def _ranked_from_scores(scores: Mapping[int, float], *, top_n: int) -> tuple[int, ...]:
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores.get(number, 0.0), number))
    return tuple(ranked[:top_n])


def _ranked_dbscan_hot(row: stage61.Record, scores: Mapping[int, float], *, top_n: int) -> tuple[int, ...]:
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores.get(number, 0.0), -row.state.support[number], number))
    return tuple(ranked[:top_n])


def _score_norm(scores: Mapping[int, float]) -> dict[int, float]:
    values = [float(scores.get(number, 0.0)) for number in stage61.NUMBER_UNIVERSE]
    low, high = min(values), max(values)
    if high == low:
        return {number: 0.0 for number in stage61.NUMBER_UNIVERSE}
    return {number: (float(scores.get(number, 0.0)) - low) / (high - low) for number in stage61.NUMBER_UNIVERSE}


def _ranking_norm(ranking: Sequence[int]) -> dict[int, float]:
    rank_map = {int(number): index for index, number in enumerate(ranking)}
    total = max(1, len(stage61.NUMBER_UNIVERSE) - 1)
    return {number: 1.0 - rank_map.get(number, total) / total for number in stage61.NUMBER_UNIVERSE}


def _candidate_penalty(candidates: Sequence[int]) -> dict[int, float]:
    penalty = {number: 0.0 for number in stage61.NUMBER_UNIVERSE}
    total = max(1, len(candidates))
    for index, number in enumerate(candidates):
        penalty[int(number)] = 1.0 - index / total
    return penalty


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
    names = {
        "baseline_positive",
        "organic_pair_after10",
        "organic_pair_dbscan35_after10",
        "organic_pair_dbscan100_after10",
        "organic_pair_dbscan140_after10",
    }
    for row in pool_layer["split_validation"]["by_pool_size"].values():
        names.add(str(row["selected"]))
    for row in _top_pool_deltas(pool_layer["delta_vs_baseline"])[:3]:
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
    specs: Sequence[OrganicSpec],
    cache: OrganicCache,
    focus_plans: Sequence[str],
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = _forward_record(live, history_rows)
    selected = _forward_specs(specs, focus_plans)
    return {
        "target_period": row.period,
        "organic_candidates": {spec.name: list(_ranked_forward(row, spec, cache, len(history_rows))) for spec in selected},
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


def _forward_specs(specs: Sequence[OrganicSpec], focus_plans: Sequence[str]) -> tuple[OrganicSpec, ...]:
    names = {name.replace("_after10", "") for name in focus_plans if name != "baseline_positive"}
    selected = [spec for spec in specs if spec.name in names]
    return tuple(selected[:4] or specs[:4])


def _ranked_forward(row: stage61.Record, spec: OrganicSpec, cache: OrganicCache, index: int) -> tuple[int, ...]:
    scores = _organic_scores(row, spec, cache, index=index)
    ranked = sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores[number], -row.state.support[number], number))
    return tuple(ranked[: spec.top_n])


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    selected = {}
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        if float(row["delta_vs_baseline"]["mean_diff"]) > 0:
            selected[size] = row["selected"]
    return {
        "production_allowed": False,
        "shadow_pool_candidates": selected,
        "recommendation": "use_as_shadow_fusion_only_until_rolling_gate_beats_stage68",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage69_organic_signal_fusion_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage69_organic_signal_fusion_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage69 - Organic Signal Fusion",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        "",
        "## Pool Split",
        "",
        "| pool | selected | test avg | baseline avg | delta |",
        "|---|---|---:|---:|---:|",
    ]
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        delta = float(row["delta_vs_baseline"]["mean_diff"])
        lines.append(f"| {size} | {row['selected']} | {row['test']['avg_hits']:.3f} | {row['baseline_test']['avg_hits']:.3f} | {delta:+.3f} |")
    lines.extend(["", "## Top Full Pool Deltas", ""])
    for row in _top_pool_deltas(payload["pool_layer"]["delta_vs_baseline"])[:10]:
        lines.append(f"- `{row['key']}` delta `{row['delta']:+.3f}`, left `{row['left_better']}`, right `{row['right_better']}`")
    lines.extend(["", "## Buy Probe", ""])
    for row in payload["buy_probe"]["top_test_roi"][:8]:
        test = row["test"]
        lines.append(f"- `{row['key']}` ROI `{test['roi']:.3f}`, avg `{test['avg_best_hits']:.3f}`, hit4+ `{test['hit4plus_count']}`")
    lines.extend(["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"])
    for name, values in payload["forward"]["organic_candidates"].items():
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


def _parse_args(argv: Sequence[str] | None = None) -> Stage69Config:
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
    return Stage69Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage69] pool split:")
    for size, row in result["pool_layer"]["split_validation"]["by_pool_size"].items():
        delta = float(row["delta_vs_baseline"]["mean_diff"])
        print(f"  pool{size}: {row['selected']} delta={delta:+.3f}")
