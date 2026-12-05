"""Stage70 - retrain rankers on organic signal features."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
from co_data_mingpan.negative_pool_core import organic_features as stage69
from co_data_mingpan.negative_pool_core import records as stage61

TRAIN_FRACTION = 0.5
POOL_SIZES = (20, 30, 40)
GAP_CAP = 60.0
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v104_stage70_retrained_organic_ranker_20260527"


@dataclass(frozen=True)
class Stage70Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class TrainedRanker:
    name: str
    model: Any


def run(config: Stage70Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    split = int(len(records) * TRAIN_FRACTION)
    cache = stage69.OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    rankers = _train_rankers(records[:split], cache)
    plans = _plan_matrix(records, rankers, cache)
    pool_layer = _pool_layer(records, plans)
    focus_plans = _focus_plans(pool_layer)
    payload = {
        "stage": "stage70_retrained_organic_ranker",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "retraining_on_new_organic_sources_can_improve_shadow_rankings",
        "config": _config_payload(config),
        "feature_names": list(_feature_names()),
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "train_periods": split,
        "pool_layer": pool_layer,
        "test_diagnostic": {"top_pool_deltas": _test_pool_deltas(records, plans)},
        "buy_probe": _buy_probe(records, plans, focus_plans),
        "forward": _forward(config.live_forecast_path, history_rows, rankers, cache),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage70Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "train_fraction": TRAIN_FRACTION,
        "integration": "trained_score_after_top10",
    }


def _train_rankers(records: Sequence[stage61.Record], cache: stage69.OrganicCache) -> tuple[TrainedRanker, ...]:
    x_train, y_train = _dataset(records, cache)
    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.35, max_iter=1000, solver="lbfgs", random_state=70),
    )
    logistic_balanced = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, solver="lbfgs", random_state=70),
    )
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.045,
        max_iter=140,
        max_leaf_nodes=15,
        l2_regularization=0.05,
        random_state=70,
    )
    return (
        TrainedRanker("trained_logistic", logistic.fit(x_train, y_train)),
        TrainedRanker("trained_logistic_balanced", logistic_balanced.fit(x_train, y_train)),
        TrainedRanker("trained_hgb", hgb.fit(x_train, y_train)),
    )


def _dataset(records: Sequence[stage61.Record], cache: stage69.OrganicCache) -> tuple[np.ndarray, np.ndarray]:
    rows, labels = [], []
    for row in records:
        index = cache.history_index(row.period)
        for number in stage61.NUMBER_UNIVERSE:
            rows.append(_feature_row(row, cache, index=index, number=number))
            labels.append(int(number in row.actual))
    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int)


def _feature_names() -> tuple[str, ...]:
    return (
        "base_rank",
        "pair_lift",
        "cluster_event",
        "dbscan_hot",
        "cluster_hot",
        "support",
        "count",
        "recent5",
        "recent30",
        "gap",
        "repeat_prev",
        "zone_prev",
        "pair_guarded",
        "pair_cluster",
        "organic_balanced",
    )


def _feature_row(row: stage61.Record, cache: stage69.OrganicCache, *, index: int, number: int) -> list[float]:
    maps = cache.features(index=index, row=row)
    pair = maps["pair"][number]
    cluster = maps["cluster"][number]
    dbscan = maps["dbscan_hot"][number]
    cluster_hot = maps["cluster_hot"][number]
    organic = 0.20 * maps["base"][number] + 0.90 * pair + 0.45 * cluster - 0.30 * dbscan - 0.20 * cluster_hot
    return [
        maps["base"][number],
        pair,
        cluster,
        dbscan,
        cluster_hot,
        float(row.state.support[number]),
        float(row.state.count[number]),
        float(row.temporal.recent5[number]) / 5.0,
        float(row.temporal.recent30[number]) / 30.0,
        min(float(row.temporal.gap[number]), GAP_CAP) / GAP_CAP,
        float(number in row.temporal.previous_draw),
        _zone_prev_count(row, number) / 10.0,
        pair * (1.0 - dbscan),
        pair * cluster,
        organic,
    ]


def _zone_prev_count(row: stage61.Record, number: int) -> int:
    start = ((int(number) - 1) // 10) * 10 + 1
    return sum(value in row.temporal.previous_draw for value in range(start, start + 10))


def _plan_matrix(
    records: Sequence[stage61.Record],
    rankers: Sequence[TrainedRanker],
    cache: stage69.OrganicCache,
) -> dict[str, list[Plan]]:
    rows = {"baseline_positive": [_baseline_plan(row) for row in records]}
    organic_spec = stage69.OrganicSpec("organic_balanced", 0.20, 0.90, 0.45, 0.30, 0.20, 16)
    rows["organic_balanced_after10"] = [_organic_plan(row, organic_spec, cache) for row in records]
    for ranker in rankers:
        rows[f"{ranker.name}_after10"] = [_trained_plan(row, ranker, cache) for row in records]
    return rows


def _baseline_plan(row: stage61.Record) -> Plan:
    ranking = complete_ranking(row.state.positive)
    return Plan("baseline_positive", "baseline", ranking, ranking[:40], ())


def _organic_plan(row: stage61.Record, spec: stage69.OrganicSpec, cache: stage69.OrganicCache) -> Plan:
    index = cache.history_index(row.period)
    scores = stage69._organic_scores(row, spec, cache, index=index)
    ranking = _after_top10_ranking(row, scores)
    return Plan("organic_balanced", "organic_fixed", ranking, ranking[:40], ())


def _trained_plan(row: stage61.Record, ranker: TrainedRanker, cache: stage69.OrganicCache) -> Plan:
    index = cache.history_index(row.period)
    x_test = np.asarray([_feature_row(row, cache, index=index, number=number) for number in stage61.NUMBER_UNIVERSE])
    probabilities = ranker.model.predict_proba(x_test)[:, 1]
    scores = {number: float(score) for number, score in zip(stage61.NUMBER_UNIVERSE, probabilities)}
    ranking = _after_top10_ranking(row, scores)
    return Plan(ranker.name, "trained_ranker", ranking, ranking[:40], ())


def _after_top10_ranking(row: stage61.Record, scores: Mapping[int, float]) -> tuple[int, ...]:
    prefix = tuple(row.state.positive[:10])
    tail = tuple(number for number in row.state.positive[10:] if number not in set(prefix))
    candidates = sorted(tail, key=lambda number: (-scores[number], -row.state.support[number], number))[:16]
    remainder = tuple(number for number in tail if number not in set(candidates))
    return complete_ranking(prefix + tuple(candidates) + remainder)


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
    names = {"baseline_positive", "organic_balanced_after10"}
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
    rankers: Sequence[TrainedRanker],
    cache: stage69.OrganicCache,
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = _forward_record(live, history_rows)
    index = len(history_rows)
    return {
        "target_period": row.period,
        "trained_candidates": {ranker.name: list(_ranked_forward(row, ranker, cache, index)) for ranker in rankers},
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


def _ranked_forward(row: stage61.Record, ranker: TrainedRanker, cache: stage69.OrganicCache, index: int) -> tuple[int, ...]:
    x_test = np.asarray([_feature_row(row, cache, index=index, number=number) for number in stage61.NUMBER_UNIVERSE])
    probabilities = ranker.model.predict_proba(x_test)[:, 1]
    scores = {number: float(score) for number, score in zip(stage61.NUMBER_UNIVERSE, probabilities)}
    ranking = _after_top10_ranking(row, scores)
    return ranking[10:26]


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    selected = {}
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        if str(row["selected"]).startswith("trained") and float(row["delta_vs_baseline"]["mean_diff"]) > 0:
            selected[size] = row["selected"]
    return {
        "production_allowed": False,
        "trained_shadow_candidates": selected,
        "recommendation": "compare_trained_ranker_against_stage69_before_mainline_use",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage70_retrained_organic_ranker_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage70_retrained_organic_ranker_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage70 - Retrained Organic Ranker",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        f"- train_periods: `{payload['train_periods']}`",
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
    lines.extend(["", "## Top Test Pool Deltas", ""])
    for row in payload["test_diagnostic"]["top_pool_deltas"][:10]:
        lines.append(f"- `{row['key']}` delta `{row['delta']:+.3f}`, test `{row['test_avg']:.3f}` vs `{row['baseline_avg']:.3f}`")
    lines.extend(["", "## Buy Probe", ""])
    for row in payload["buy_probe"]["top_test_roi"][:8]:
        test = row["test"]
        lines.append(f"- `{row['key']}` ROI `{test['roi']:.3f}`, avg `{test['avg_best_hits']:.3f}`, hit4+ `{test['hit4plus_count']}`")
    lines.extend(["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"])
    for name, values in payload["forward"]["trained_candidates"].items():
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


def _test_pool_deltas(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> list[dict[str, Any]]:
    split = int(len(records) * TRAIN_FRACTION)
    out = []
    baseline = plans["baseline_positive"]
    for name, plan_rows in plans.items():
        if name == "baseline_positive":
            continue
        for size in POOL_SIZES:
            selected = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, plan_rows)]
            base = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, baseline)]
            delta = stage61._delta(selected[split:], base[split:])
            out.append({
                "key": f"{name}::pool{size}",
                "delta": float(delta["mean_diff"]),
                "test_avg": float(hit_summary(selected[split:])["avg_hits"]),
                "baseline_avg": float(hit_summary(base[split:])["avg_hits"]),
            })
    return sorted(out, key=lambda row: (-row["delta"], row["key"]))


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def _parse_args(argv: Sequence[str] | None = None) -> Stage70Config:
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
    return Stage70Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage70] pool split:")
    for size, row in result["pool_layer"]["split_validation"]["by_pool_size"].items():
        delta = float(row["delta_vs_baseline"]["mean_diff"])
        print(f"  pool{size}: {row['selected']} delta={delta:+.3f}")
