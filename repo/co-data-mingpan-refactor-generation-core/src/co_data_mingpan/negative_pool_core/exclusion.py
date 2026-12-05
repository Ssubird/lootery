"""Stage72 - exclusion-first retraining and reranking through NumberSource rows."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.fusion import residual_attention_ml as residual_ml
from co_data_mingpan.negative_pool_core.common import (
    Plan,
    complete_ranking,
    hit_summary,
    pool_hits,
)
from co_data_mingpan.negative_pool_core import records as stage61
from co_data_mingpan.negative_pool_core import source_enrichment as stage71

TRAIN_FRACTION = 0.5
POOL_SIZES = (20, 30, 40)
EXCLUDE_SIZES = (6, 8, 10, 12, 16)
PROTECT_PREFIXES = (0, 5, 10)
NEGATIVE_METHODS = (
    "trained_lowprob",
    "dbscan_hot",
    "cluster_hot",
    "low_pair",
    "combo_hot_minus_support",
    "model_plus_hot_minus_pair",
)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v106_stage72_exclusion_rerank_architecture_20260527"


@dataclass(frozen=True)
class Stage72Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class RankedPeriod:
    period: str
    positive_rank: tuple[int, ...]
    negative_rank: tuple[int, ...]
    probabilities: dict[int, float]


def run(config: Stage72Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    split = int(len(records) * TRAIN_FRACTION)
    cache = stage71.stage69.OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    source_rows = stage71._source_rows(records, cache)
    model = _train_model(source_rows[:split])
    ranked = [_rank_period(model, row) for row in source_rows[split:]]
    test_records = records[split:]
    negative_ranks = _negative_rank_matrix(test_records, ranked, cache)
    plans = _plans(test_records, ranked, negative_ranks)
    payload = {
        "stage": "stage72_exclusion_rerank_architecture",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "architecture_retraining_should_first_learn_exclusion_then_rerank_remaining_numbers",
        "config": _config_payload(config),
        "source_names": list(stage71.SOURCE_NAMES),
        "period_count": len(records),
        "train_periods": split,
        "test_periods": len(test_records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "exclusion_layer": _exclusion_layer(test_records, negative_ranks),
        "rerank_layer": _rerank_layer(test_records, plans),
        "forward": _forward(config.live_forecast_path, history_rows, cache, model),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage72Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "train_fraction": TRAIN_FRACTION,
        "integration": "NumberSource -> train hit-probability model -> exclude low-probability numbers -> rerank rest",
    }


def _train_model(rows: Sequence[Mapping[str, stage71.NumberSource]]) -> ExtraTreesClassifier:
    matrix = residual_ml.build_training_matrix(rows, stage71.SOURCE_NAMES)
    model = ExtraTreesClassifier(
        n_estimators=160,
        max_depth=9,
        min_samples_leaf=7,
        class_weight="balanced",
        random_state=72,
        n_jobs=1,
    )
    model.fit(matrix.features, matrix.labels)
    return model


def _rank_period(model: ExtraTreesClassifier, row: Mapping[str, stage71.NumberSource]) -> RankedPeriod:
    probabilities = _probabilities(model, row)
    positive = tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-probabilities[number], number)))
    negative = tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (probabilities[number], number)))
    return RankedPeriod(next(iter(row.values())).period, positive, negative, probabilities)


def _probabilities(model: ExtraTreesClassifier, row: Mapping[str, stage71.NumberSource]) -> dict[int, float]:
    features = np.asarray(
        [residual_ml.feature_row(row, stage71.SOURCE_NAMES, number) for number in stage61.NUMBER_UNIVERSE],
        dtype=np.float32,
    )
    values = model.predict_proba(features)[:, 1]
    return {number: float(value) for number, value in zip(stage61.NUMBER_UNIVERSE, values)}


def _negative_rank_matrix(
    records: Sequence[stage61.Record],
    ranked: Sequence[RankedPeriod],
    cache: stage71.stage69.OrganicCache,
) -> dict[str, list[tuple[int, ...]]]:
    rows = {name: [] for name in NEGATIVE_METHODS}
    for row, period_rank in zip(records, ranked):
        features = cache.features(index=cache.history_index(row.period), row=row)
        rows["trained_lowprob"].append(period_rank.negative_rank)
        rows["dbscan_hot"].append(_rank_feature(row, features["dbscan_hot"], reverse=True))
        rows["cluster_hot"].append(_rank_feature(row, features["cluster_hot"], reverse=True))
        rows["low_pair"].append(_rank_feature(row, features["pair"], reverse=False))
        rows["combo_hot_minus_support"].append(_combo_negative_rank(row, features, period_rank, "source"))
        rows["model_plus_hot_minus_pair"].append(_combo_negative_rank(row, features, period_rank, "hybrid"))
    return rows


def _rank_feature(row: stage61.Record, scores: Mapping[int, float], *, reverse: bool) -> tuple[int, ...]:
    if reverse:
        return tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores[number], -row.state.support[number], number)))
    return tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (scores[number], -row.state.support[number], number)))


def _combo_negative_rank(
    row: stage61.Record,
    features: Mapping[str, Mapping[int, float]],
    ranked: RankedPeriod,
    mode: str,
) -> tuple[int, ...]:
    scores = {
        number: _combo_negative_score(number, features, ranked, mode)
        for number in stage61.NUMBER_UNIVERSE
    }
    return tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores[number], -row.state.support[number], number)))


def _combo_negative_score(
    number: int,
    features: Mapping[str, Mapping[int, float]],
    ranked: RankedPeriod,
    mode: str,
) -> float:
    if mode == "hybrid":
        return (
            0.70 * (1.0 - ranked.probabilities[number])
            + 0.80 * features["dbscan_hot"][number]
            + 0.40 * features["cluster_hot"][number]
            - 0.35 * features["pair"][number]
        )
    return (
        1.25 * features["dbscan_hot"][number]
        + 0.80 * features["cluster_hot"][number]
        - 0.50 * features["pair"][number]
        - 0.30 * features["cluster"][number]
        - 0.20 * features["base"][number]
    )


def _plans(
    records: Sequence[stage61.Record],
    ranked: Sequence[RankedPeriod],
    negative_ranks: Mapping[str, Sequence[Sequence[int]]],
) -> dict[str, list[Plan]]:
    rows: dict[str, list[Plan]] = {"baseline_positive": [], "trained_full_rerank": [], "trained_after10": []}
    for method in NEGATIVE_METHODS:
        for size in EXCLUDE_SIZES:
            for prefix in PROTECT_PREFIXES:
                rows[f"{method}_exclude{size}_p{prefix}_main"] = []
                rows[f"{method}_exclude{size}_p{prefix}_rerank"] = []
    for row, period_rank in zip(records, ranked):
        rows["baseline_positive"].append(_plan("baseline_positive", "baseline", row.state.positive, ()))
        rows["trained_full_rerank"].append(_plan("trained_full_rerank", "full_rerank", period_rank.positive_rank, ()))
        rows["trained_after10"].append(_plan("trained_after10", "after10_rerank", _insert_after_prefix(row, period_rank, 10), ()))
    _append_exclusion_plans(rows, records, ranked, negative_ranks)
    return rows


def _append_exclusion_plans(
    rows: dict[str, list[Plan]],
    records: Sequence[stage61.Record],
    ranked: Sequence[RankedPeriod],
    negative_ranks: Mapping[str, Sequence[Sequence[int]]],
) -> None:
    for method, method_ranks in negative_ranks.items():
        for row, period_rank, negative_rank in zip(records, ranked, method_ranks):
            for size in EXCLUDE_SIZES:
                for prefix in PROTECT_PREFIXES:
                    blocked = _negative_pool_from_rank(row, negative_rank, size=size, protected_prefix=prefix)
                    _append_pair(rows, method, row, period_rank, blocked, size=size, prefix=prefix)


def _append_pair(
    rows: dict[str, list[Plan]],
    method: str,
    row: stage61.Record,
    ranked: RankedPeriod,
    blocked: Sequence[int],
    *,
    size: int,
    prefix: int,
) -> None:
    rows[f"{method}_exclude{size}_p{prefix}_main"].append(
        _plan("main_minus_negative", "exclude_then_main", _remove_then_append(row.state.positive, blocked), blocked)
    )
    rows[f"{method}_exclude{size}_p{prefix}_rerank"].append(
        _plan("rerank_minus_negative", "exclude_then_rerank", _remove_then_append(ranked.positive_rank, blocked), blocked)
    )


def _plan(name: str, family: str, ranking: Sequence[int], negative_pool: Sequence[int]) -> Plan:
    full = complete_ranking(tuple(ranking))
    return Plan(name=name, family=family, ranking=full, big_pool=full[:40], negative_pool=tuple(negative_pool))


def _insert_after_prefix(row: stage61.Record, ranked: RankedPeriod, prefix_size: int) -> tuple[int, ...]:
    prefix = tuple(row.state.positive[:prefix_size])
    added = tuple(number for number in ranked.positive_rank if number not in set(prefix))[:16]
    tail = tuple(number for number in row.state.positive[prefix_size:] if number not in set(added))
    return complete_ranking(prefix + added + tail)


def _negative_pool(row: stage61.Record, ranked: RankedPeriod, *, size: int, protected_prefix: int) -> tuple[int, ...]:
    return _negative_pool_from_rank(row, ranked.negative_rank, size=size, protected_prefix=protected_prefix)


def _negative_pool_from_rank(
    row: stage61.Record,
    negative_rank: Sequence[int],
    *,
    size: int,
    protected_prefix: int,
) -> tuple[int, ...]:
    protected = set(row.state.positive[:protected_prefix])
    return tuple(number for number in negative_rank if number not in protected)[:size]


def _remove_then_append(ranking: Sequence[int], blocked: Sequence[int]) -> tuple[int, ...]:
    blocked_set = set(blocked)
    return complete_ranking(tuple(number for number in ranking if number not in blocked_set) + tuple(blocked))


def _exclusion_layer(
    records: Sequence[stage61.Record],
    negative_ranks: Mapping[str, Sequence[Sequence[int]]],
) -> dict[str, Any]:
    rows = []
    for method, method_ranks in negative_ranks.items():
        for size in EXCLUDE_SIZES:
            for prefix in PROTECT_PREFIXES:
                values = [
                    pool_hits(_negative_pool_from_rank(row, rank, size=size, protected_prefix=prefix), row.actual)
                    for row, rank in zip(records, method_ranks)
                ]
                rows.append(_exclusion_row(method, size, prefix, values))
    return {"candidates": sorted(rows, key=lambda row: (float(row["delta_vs_random"]), row["key"]))}


def _exclusion_row(method: str, size: int, prefix: int, values: Sequence[int]) -> dict[str, Any]:
    summary = hit_summary(values)
    return {
        "key": f"{method}_exclude{size}_p{prefix}",
        "method": method,
        "size": size,
        "protected_prefix": prefix,
        "expected_random_hits": round(size * 0.25, 6),
        "hit_summary": summary,
        "delta_vs_random": round(float(summary["avg_hits"]) - size * 0.25, 6),
        "zero_hit_count": sum(value == 0 for value in values),
        "one_or_less_count": sum(value <= 1 for value in values),
    }


def _rerank_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    baseline = plans["baseline_positive"]
    rows = {}
    for name, plan_rows in plans.items():
        rows[name] = {}
        for size in POOL_SIZES:
            selected = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, plan_rows)]
            base = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, baseline)]
            rows[name][str(size)] = {
                "test": hit_summary(selected),
                "baseline_test": hit_summary(base),
                "delta_vs_baseline": stage61._delta(selected, base),
            }
    return {"by_plan": rows, "top_deltas": _top_pool_deltas(rows)}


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


def _forward(
    live_path: Path,
    history_rows: Sequence[stage61.Draw],
    cache: stage71.stage69.OrganicCache,
    model: ExtraTreesClassifier,
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = stage71._forward_record(live, history_rows)
    sources = stage71._source_row(row, cache, index_override=len(history_rows))
    ranked = _rank_period(model, sources)
    features = cache.features(index=len(history_rows), row=row)
    dbscan_rank = _rank_feature(row, features["dbscan_hot"], reverse=True)
    blocked = _negative_pool_from_rank(row, dbscan_rank, size=6, protected_prefix=10)
    reranked = _remove_then_append(ranked.positive_rank, blocked)
    return {
        "target_period": row.period,
        "negative_pool_dbscan_hot_exclude6_p10": list(blocked),
        "trained_rerank_top20": list(ranked.positive_rank[:20]),
        "exclude_then_rerank_top20": list(reranked[:20]),
    }


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    best_negative = payload["exclusion_layer"]["candidates"][0]
    best_pool = payload["rerank_layer"]["top_deltas"][0]
    return {
        "production_allowed": False,
        "exclusion_signal_positive": float(best_negative["delta_vs_random"]) < 0,
        "best_exclusion_key": best_negative["key"],
        "best_pool_key": best_pool["key"],
        "best_pool_delta": best_pool["delta"],
        "recommendation": "promote_only_as_shadow_exclusion_gate_if_rolling_live_validation_stays_positive",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage72_exclusion_rerank_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage72_exclusion_rerank_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage72 - Exclusion-First Architecture Rerank",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        f"- train/test: `{payload['train_periods']}` / `{payload['test_periods']}`",
        "",
        "## Exclusion Layer",
        "",
    ]
    for row in payload["exclusion_layer"]["candidates"][:12]:
        hits = row["hit_summary"]
        lines.append(
            f"- `{row['key']}` avg `{hits['avg_hits']:.3f}` vs random `{row['expected_random_hits']:.3f}`, "
            f"delta `{row['delta_vs_random']:+.3f}`, zero `{row['zero_hit_count']}`"
        )
    lines.extend(["", "## Rerank Layer", ""])
    for row in payload["rerank_layer"]["top_deltas"][:15]:
        lines.append(f"- `{row['key']}` delta `{row['delta']:+.3f}`, test `{row['test_avg']:.3f}` vs `{row['baseline_avg']:.3f}`")
    lines.extend(["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"])
    lines.append(f"- negative_pool_dbscan_hot_exclude6_p10: `{_fmt(payload['forward']['negative_pool_dbscan_hot_exclude6_p10'])}`")
    lines.append(f"- trained_rerank_top20: `{_fmt(payload['forward']['trained_rerank_top20'])}`")
    lines.append(f"- exclude_then_rerank_top20: `{_fmt(payload['forward']['exclude_then_rerank_top20'])}`")
    return "\n".join(lines) + "\n"


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def _parse_args(argv: Sequence[str] | None = None) -> Stage72Config:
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
    return Stage72Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage72] best exclusion:")
    for row in result["exclusion_layer"]["candidates"][:5]:
        print(f"  {row['key']}: avg={row['hit_summary']['avg_hits']:.3f} delta={row['delta_vs_random']:+.3f}")
    print("[stage72] top pool deltas:")
    for row in result["rerank_layer"]["top_deltas"][:5]:
        print(f"  {row['key']}: delta={row['delta']:+.3f}")
