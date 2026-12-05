"""Stage73 - positive reranking objective after dbscan exclusion."""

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

from co_data_mingpan.negative_pool_core.common import Plan, complete_ranking, hit_summary, pool_hits
from co_data_mingpan.negative_pool_core import exclusion as stage72
from co_data_mingpan.negative_pool_core import organic_features as stage69
from co_data_mingpan.negative_pool_core import records as stage61
from co_data_mingpan.negative_pool_core import source_enrichment as stage71

TRAIN_FRACTION = 0.5
POOL_SIZES = (12, 20, 30, 40)
PROTECTED_PREFIX = 10
NEGATIVE_SIZE = 6
INSERT_COUNT = 20
GAP_CAP = 60.0
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v107_stage73_positive_rerank_optimizer_20260527"


@dataclass(frozen=True)
class Stage73Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class RankerBundle:
    pairwise: Any
    pointwise: Any


def run(config: Stage73Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    split = int(len(records) * TRAIN_FRACTION)
    cache = stage69.OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    bundle = _train_rankers(records[:split], cache)
    plans = _plan_matrix(records[split:], cache, bundle)
    payload = {
        "stage": "stage73_positive_rerank_optimizer",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "after_negative_filtering_positive_ranking_should_be_a_candidate_window_rerank_not_full_80_shuffle",
        "config": _config_payload(config),
        "period_count": len(records),
        "train_periods": split,
        "test_periods": len(records) - split,
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "pool_layer": _pool_layer(records[split:], plans),
        "rank_diagnostic": _rank_diagnostic(records[split:], plans),
        "forward": _forward(config.live_forecast_path, history_rows, cache, bundle),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage73Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "train_fraction": TRAIN_FRACTION,
        "negative_gate": f"dbscan_hot_exclude{NEGATIVE_SIZE}_p{PROTECTED_PREFIX}",
        "integration": "candidate-generation + exclusion gate + local rerank window",
    }


def _train_rankers(records: Sequence[stage61.Record], cache: stage69.OrganicCache) -> RankerBundle:
    x_pair, y_pair = _pairwise_dataset(records, cache)
    x_point, y_point, weights = _pointwise_dataset(records, cache)
    pairwise = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, random_state=73))
    pointwise = HistGradientBoostingClassifier(
        learning_rate=0.035,
        max_iter=90,
        max_leaf_nodes=12,
        l2_regularization=0.10,
        random_state=73,
    )
    return RankerBundle(
        pairwise=pairwise.fit(x_pair, y_pair),
        pointwise=pointwise.fit(x_point, y_point, sample_weight=weights),
    )


def _pairwise_dataset(records: Sequence[stage61.Record], cache: stage69.OrganicCache) -> tuple[np.ndarray, np.ndarray]:
    rows, labels = [], []
    for row in records:
        feature_map = _feature_map(row, cache)
        candidates = _candidate_window(row, cache)
        positives = [number for number in candidates if number in row.actual]
        negatives = [number for number in candidates if number not in row.actual]
        for positive in positives:
            for negative in negatives:
                diff = np.asarray(feature_map[positive]) - np.asarray(feature_map[negative])
                rows.append(diff.tolist())
                labels.append(1)
                rows.append((-diff).tolist())
                labels.append(0)
    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int)


def _pointwise_dataset(records: Sequence[stage61.Record], cache: stage69.OrganicCache) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, labels, weights = [], [], []
    for row in records:
        feature_map = _feature_map(row, cache)
        candidates = set(_candidate_window(row, cache))
        for number in candidates:
            rows.append(feature_map[number])
            labels.append(int(number in row.actual))
            weights.append(_point_weight(row, number))
    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int), np.asarray(weights, dtype=float)


def _point_weight(row: stage61.Record, number: int) -> float:
    rank = _rank_position(row.state.positive, number)
    hit_boost = 4.0 if number in row.actual else 1.0
    return hit_boost * (1.0 + max(0.0, (30.0 - float(rank)) / 30.0))


def _feature_map(
    row: stage61.Record,
    cache: stage69.OrganicCache,
    *,
    index_override: int | None = None,
) -> dict[int, list[float]]:
    index = _history_index(row, cache, index_override)
    maps = cache.features(index=index, row=row)
    organic_purchase = _organic_scores(row, cache, index=index, purchase=True)
    organic_balanced = _organic_scores(row, cache, index=index, purchase=False)
    return {
        number: _feature_row(row, maps, organic_purchase, organic_balanced, number)
        for number in stage61.NUMBER_UNIVERSE
    }


def _organic_scores(
    row: stage61.Record,
    cache: stage69.OrganicCache,
    *,
    index: int,
    purchase: bool,
) -> dict[int, float]:
    if purchase:
        spec = stage69.OrganicSpec("organic_pair_dbscan100", 0.15, 1.0, 0.0, 1.0, 0.0, 16)
    else:
        spec = stage69.OrganicSpec("organic_balanced", 0.20, 0.9, 0.45, 0.30, 0.20, 16)
    return stage69._organic_scores(row, spec, cache, index=index)


def _feature_row(
    row: stage61.Record,
    maps: Mapping[str, Mapping[int, float]],
    organic_purchase: Mapping[int, float],
    organic_balanced: Mapping[int, float],
    number: int,
) -> list[float]:
    return [
        maps["base"][number],
        maps["pair"][number],
        maps["cluster"][number],
        maps["dbscan_hot"][number],
        maps["cluster_hot"][number],
        organic_purchase[number],
        organic_balanced[number],
        1.0 / float(_rank_position(row.state.positive, number)),
        float(row.state.support[number]),
        float(row.state.count[number]),
        float(row.temporal.recent5[number]) / 5.0,
        float(row.temporal.recent30[number]) / 30.0,
        min(float(row.temporal.gap[number]), GAP_CAP) / GAP_CAP,
        float(number in row.temporal.previous_draw),
        _zone_previous(row, number) / 10.0,
    ]


def _candidate_window(
    row: stage61.Record,
    cache: stage69.OrganicCache,
    *,
    index_override: int | None = None,
) -> tuple[int, ...]:
    index = _history_index(row, cache, index_override)
    maps = cache.features(index=index, row=row)
    organic = _organic_scores(row, cache, index=index, purchase=True)
    pair_rank = _rank_scores(row, maps["pair"])
    organic_rank = _rank_scores(row, organic)
    return complete_ranking(tuple(row.state.positive[:40]) + pair_rank[:24] + organic_rank[:24])[:48]


def _rank_scores(row: stage61.Record, scores: Mapping[int, float]) -> tuple[int, ...]:
    return tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores[number], -row.state.support[number], number)))


def _zone_previous(row: stage61.Record, number: int) -> int:
    start = ((int(number) - 1) // 10) * 10 + 1
    return sum(value in row.temporal.previous_draw for value in range(start, start + 10))


def _plan_matrix(
    records: Sequence[stage61.Record],
    cache: stage69.OrganicCache,
    bundle: RankerBundle,
) -> dict[str, list[Plan]]:
    names = (
        "baseline_main",
        "kill_main",
        "kill_pair_after10",
        "kill_organic_purchase_after10",
        "kill_pair_organic_blend_after10",
        "kill_pairwise_after10",
        "kill_pointwise_after10",
    )
    return {name: [_build_plan(name, row, cache, bundle) for row in records] for name in names}


def _build_plan(
    name: str,
    row: stage61.Record,
    cache: stage69.OrganicCache,
    bundle: RankerBundle,
    *,
    index_override: int | None = None,
) -> Plan:
    blocked = _negative_pool(row, cache, index_override=index_override)
    if name == "baseline_main":
        ranking = complete_ranking(row.state.positive)
    elif name == "kill_main":
        ranking = _remove_then_append(row.state.positive, blocked)
    else:
        ranking = _ranking_for_strategy(name, row, cache, bundle, blocked, index_override=index_override)
    return Plan(name=name, family="stage73_positive_rerank", ranking=ranking, big_pool=ranking[:40], negative_pool=blocked)


def _ranking_for_strategy(
    name: str,
    row: stage61.Record,
    cache: stage69.OrganicCache,
    bundle: RankerBundle,
    blocked: Sequence[int],
    *,
    index_override: int | None = None,
) -> tuple[int, ...]:
    if name == "kill_pair_after10":
        candidates = _positive_candidates(row, cache, "pair", index_override=index_override)
    elif name == "kill_organic_purchase_after10":
        candidates = _positive_candidates(row, cache, "organic_purchase", index_override=index_override)
    elif name == "kill_pair_organic_blend_after10":
        candidates = _blend_candidates(row, cache, index_override=index_override)
    elif name == "kill_pairwise_after10":
        candidates = _model_candidates(row, cache, bundle.pairwise, "pairwise", index_override=index_override)
    elif name == "kill_pointwise_after10":
        candidates = _model_candidates(row, cache, bundle.pointwise, "pointwise", index_override=index_override)
    else:
        raise ValueError(f"unknown plan: {name}")
    return _insert_after10(row, candidates, blocked)


def _negative_pool(
    row: stage61.Record,
    cache: stage69.OrganicCache,
    *,
    index_override: int | None = None,
) -> tuple[int, ...]:
    maps = cache.features(index=_history_index(row, cache, index_override), row=row)
    rank = stage72._rank_feature(row, maps["dbscan_hot"], reverse=True)
    return stage72._negative_pool_from_rank(row, rank, size=NEGATIVE_SIZE, protected_prefix=PROTECTED_PREFIX)


def _positive_candidates(
    row: stage61.Record,
    cache: stage69.OrganicCache,
    method: str,
    *,
    index_override: int | None = None,
) -> tuple[int, ...]:
    index = _history_index(row, cache, index_override)
    maps = cache.features(index=index, row=row)
    scores = maps["pair"] if method == "pair" else _organic_scores(row, cache, index=index, purchase=True)
    return _rank_scores(row, scores)


def _blend_candidates(
    row: stage61.Record,
    cache: stage69.OrganicCache,
    *,
    index_override: int | None = None,
) -> tuple[int, ...]:
    index = _history_index(row, cache, index_override)
    maps = cache.features(index=index, row=row)
    organic = _organic_scores(row, cache, index=index, purchase=True)
    scores = {
        number: 0.45 * maps["pair"][number] + 0.35 * organic[number] + 0.20 * maps["base"][number]
        for number in stage61.NUMBER_UNIVERSE
    }
    return _rank_scores(row, scores)


def _model_candidates(
    row: stage61.Record,
    cache: stage69.OrganicCache,
    model: Any,
    mode: str,
    *,
    index_override: int | None = None,
) -> tuple[int, ...]:
    feature_map = _feature_map(row, cache, index_override=index_override)
    candidates = _candidate_window(row, cache, index_override=index_override)
    x_test = np.asarray([feature_map[number] for number in candidates], dtype=float)
    scores = _decision_scores(model, x_test, mode)
    pairs = zip(candidates, scores)
    return tuple(number for number, _score in sorted(pairs, key=lambda item: (-float(item[1]), item[0])))


def _decision_scores(model: Any, x_test: np.ndarray, mode: str) -> np.ndarray:
    if mode == "pairwise":
        return model.decision_function(x_test)
    return model.predict_proba(x_test)[:, 1]


def _history_index(
    row: stage61.Record,
    cache: stage69.OrganicCache,
    index_override: int | None,
) -> int:
    if index_override is not None:
        return int(index_override)
    return cache.history_index(row.period)


def _insert_after10(row: stage61.Record, candidates: Sequence[int], blocked: Sequence[int]) -> tuple[int, ...]:
    blocked_set = set(blocked)
    prefix = tuple(number for number in row.state.positive[:PROTECTED_PREFIX] if number not in blocked_set)
    added = tuple(number for number in candidates if number not in set(prefix) and number not in blocked_set)[:INSERT_COUNT]
    tail = tuple(number for number in row.state.positive[PROTECTED_PREFIX:] if number not in set(added) and number not in blocked_set)
    return complete_ranking(prefix + added + tail + tuple(blocked))


def _remove_then_append(ranking: Sequence[int], blocked: Sequence[int]) -> tuple[int, ...]:
    blocked_set = set(blocked)
    return complete_ranking(tuple(number for number in ranking if number not in blocked_set) + tuple(blocked))


def _pool_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    baseline = plans["baseline_main"]
    rows = {}
    for name, plan_rows in plans.items():
        rows[name] = {}
        for size in POOL_SIZES:
            selected = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, plan_rows)]
            base = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, baseline)]
            rows[name][str(size)] = _metric_row(selected, base)
    return {"by_plan": rows, "top_deltas": _top_pool_deltas(rows)}


def _metric_row(selected: Sequence[int], baseline: Sequence[int]) -> dict[str, Any]:
    return {
        "test": hit_summary(selected),
        "baseline_test": hit_summary(baseline),
        "delta_vs_baseline": stage61._delta(selected, baseline),
    }


def _top_pool_deltas(rows: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for name, by_size in rows.items():
        for size, row in by_size.items():
            delta = row["delta_vs_baseline"]
            out.append({
                "key": f"{name}::pool{size}",
                "delta": float(delta["mean_diff"]),
                "test_avg": float(row["test"]["avg_hits"]),
                "baseline_avg": float(row["baseline_test"]["avg_hits"]),
            })
    return sorted(out, key=lambda row: (-row["delta"], row["key"]))


def _rank_diagnostic(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    rows = {}
    for name, plan_rows in plans.items():
        ranks = [_actual_rank_mean(plan.ranking, row.actual) for row, plan in zip(records, plan_rows)]
        rows[name] = {"avg_actual_rank": round(stage61._mean(ranks), 6), "top12": plans[name][0].ranking[:12]}
    return rows


def _actual_rank_mean(ranking: Sequence[int], actual: frozenset[int]) -> float:
    return stage61._mean([float(_rank_position(ranking, number)) for number in actual])


def _rank_position(ranking: Sequence[int], number: int) -> int:
    try:
        return tuple(ranking).index(int(number)) + 1
    except ValueError:
        return 81


def _forward(
    live_path: Path,
    history_rows: Sequence[stage61.Draw],
    cache: stage69.OrganicCache,
    bundle: RankerBundle,
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = stage71._forward_record(live, history_rows)
    index = len(history_rows)
    return {
        "target_period": row.period,
        "plans": {
            name: list(_build_plan(name, row, cache, bundle, index_override=index).ranking[:20])
            for name in ("baseline_main", "kill_main", "kill_pair_after10", "kill_pairwise_after10")
        },
        "negative_pool": list(_negative_pool(row, cache, index_override=index)),
    }


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    best = payload["pool_layer"]["top_deltas"][0]
    return {
        "production_allowed": False,
        "best_pool_key": best["key"],
        "best_pool_delta": best["delta"],
        "ranking_model_takeover_allowed": False,
        "recommendation": "use_dbscan_exclusion_plus_source_insertion_as_shadow_not_full_model_rerank",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage73_positive_rerank_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage73_positive_rerank_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage73 - Positive Rerank Optimizer",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        f"- train/test: `{payload['train_periods']}` / `{payload['test_periods']}`",
        "",
        "## Top Pool Deltas",
        "",
    ]
    for row in payload["pool_layer"]["top_deltas"][:18]:
        lines.append(f"- `{row['key']}` delta `{row['delta']:+.3f}`, test `{row['test_avg']:.3f}` vs `{row['baseline_avg']:.3f}`")
    lines.extend(["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"])
    lines.append(f"- negative_pool: `{_fmt(payload['forward']['negative_pool'])}`")
    for name, ranking in payload["forward"]["plans"].items():
        lines.append(f"- `{name}`: `{_fmt(ranking)}`")
    return "\n".join(lines) + "\n"


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def _parse_args(argv: Sequence[str] | None = None) -> Stage73Config:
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
    return Stage73Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage73] top pool deltas:")
    for row in result["pool_layer"]["top_deltas"][:8]:
        print(f"  {row['key']}: delta={row['delta']:+.3f}")
