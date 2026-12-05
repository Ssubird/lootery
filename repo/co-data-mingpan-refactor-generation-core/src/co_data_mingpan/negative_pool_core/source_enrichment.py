"""Stage71 - source enrichment through the main architecture shape."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Mapping, Sequence

from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.fusion import residual_attention_ml as residual_ml
from co_data_mingpan.sources.models import NumberSource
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
SOURCE_NAMES = (
    "main_stage52_source",
    "pair_lift_source",
    "cluster_event_source",
    "dbscan_safe_source",
    "organic_balanced_source",
    "organic_purchase_source",
)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v105_stage71_architecture_source_enrichment_20260527"


@dataclass(frozen=True)
class Stage71Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class SourceModel:
    model: ExtraTreesClassifier
    source_names: tuple[str, ...]


def run(config: Stage71Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    split = int(len(records) * TRAIN_FRACTION)
    cache = stage69.OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    source_rows = _source_rows(records, cache)
    source_model = _train_source_model(source_rows[:split])
    residual_rankings = _rank_source_model(source_model, source_rows[split:])
    plans = _plans(records[split:], source_rows[split:], residual_rankings)
    payload = {
        "stage": "stage71_architecture_source_enrichment",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "new_sources_should_enter_main_architecture_as_NumberSource_then_residual/pool/purchase/llm_layers",
        "config": _config_payload(config),
        "period_count": len(records),
        "train_periods": split,
        "test_periods": len(records) - split,
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "source_names": list(SOURCE_NAMES),
        "source_layer": _source_layer(source_rows[split:]),
        "residual_model_layer": _residual_model_layer(records[split:], residual_rankings),
        "pool_layer": _pool_layer(records[split:], plans),
        "buy_layer": _buy_layer(records[split:], plans),
        "llm_context": _llm_context(config.live_forecast_path, history_rows, cache, source_model),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage71Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "integration": "NumberSource -> residual-style model -> pools -> buy -> llm_context",
        "train_fraction": TRAIN_FRACTION,
    }


def _source_rows(records: Sequence[stage61.Record], cache: stage69.OrganicCache) -> list[dict[str, NumberSource]]:
    return [_source_row(row, cache) for row in records]


def _source_row(
    row: stage61.Record,
    cache: stage69.OrganicCache,
    *,
    index_override: int | None = None,
) -> dict[str, NumberSource]:
    index = cache.history_index(row.period) if index_override is None else int(index_override)
    features = cache.features(index=index, row=row)
    organic_balanced = _organic_score(row, cache, index=index, name="balanced")
    organic_purchase = _organic_score(row, cache, index=index, name="purchase")
    maps = {
        "main_stage52_source": _ranking_norm(row.state.positive),
        "pair_lift_source": features["pair"],
        "cluster_event_source": features["cluster"],
        "dbscan_safe_source": {number: 1.0 - features["dbscan_hot"][number] for number in stage61.NUMBER_UNIVERSE},
        "organic_balanced_source": organic_balanced,
        "organic_purchase_source": organic_purchase,
    }
    return {
        name: NumberSource.create(
            name=name,
            family="stage71_enriched_source",
            period=row.period,
            ranked_numbers=_rank_scores(scores, row),
            actual_numbers=row.actual,
            metadata={"layer": name},
        )
        for name, scores in maps.items()
    }


def _organic_score(row: stage61.Record, cache: stage69.OrganicCache, *, index: int, name: str) -> dict[int, float]:
    if name == "purchase":
        spec = stage69.OrganicSpec("organic_pair_dbscan100", 0.15, 1.0, 0.0, 1.0, 0.0, 16)
    else:
        spec = stage69.OrganicSpec("organic_balanced", 0.20, 0.9, 0.45, 0.30, 0.20, 16)
    return stage69._organic_scores(row, spec, cache, index=index)


def _rank_scores(scores: Mapping[int, float], row: stage61.Record) -> tuple[int, ...]:
    return tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: (-scores[number], -row.state.support[number], number)))


def _ranking_norm(ranking: Sequence[int]) -> dict[int, float]:
    rank_map = {number: index for index, number in enumerate(ranking)}
    total = max(1, len(stage61.NUMBER_UNIVERSE) - 1)
    return {number: 1.0 - rank_map[number] / total for number in stage61.NUMBER_UNIVERSE}


def _train_source_model(rows: Sequence[Mapping[str, NumberSource]]) -> SourceModel:
    matrix = residual_ml.build_training_matrix(rows, SOURCE_NAMES)
    model = ExtraTreesClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=6,
        class_weight="balanced",
        random_state=71,
        n_jobs=1,
    )
    model.fit(matrix.features, matrix.labels)
    return SourceModel(model=model, source_names=SOURCE_NAMES)


def _rank_source_model(model: SourceModel, rows: Sequence[Mapping[str, NumberSource]]) -> dict[str, tuple[int, ...]]:
    return {
        next(iter(row.values())).period: residual_ml.rank_numbers(model.model, row, model.source_names)
        for row in rows
    }


def _plans(
    records: Sequence[stage61.Record],
    source_rows: Sequence[Mapping[str, NumberSource]],
    residual_rankings: Mapping[str, tuple[int, ...]],
) -> dict[str, list[Plan]]:
    rows = {"baseline_main_after10": [], "architecture_residual_after10": []}
    rows.update({f"{name}_after10": [] for name in SOURCE_NAMES})
    for record, sources in zip(records, source_rows):
        baseline = complete_ranking(record.state.positive)
        rows["baseline_main_after10"].append(Plan("baseline_main", "baseline", baseline, baseline[:40], ()))
        residual = _insert_after_top10(record, residual_rankings[record.period])
        rows["architecture_residual_after10"].append(Plan("architecture_residual", "source_model", residual, residual[:40], ()))
        for name, source in sources.items():
            ranking = _insert_after_top10(record, source.ranked_numbers)
            rows[f"{name}_after10"].append(Plan(name, "source_after10", ranking, ranking[:40], ()))
    return rows


def _insert_after_top10(row: stage61.Record, ranking: Sequence[int]) -> tuple[int, ...]:
    prefix = tuple(row.state.positive[:10])
    candidates = tuple(number for number in ranking if number not in set(prefix))[:16]
    tail = tuple(number for number in row.state.positive[10:] if number not in set(candidates))
    return complete_ranking(prefix + candidates + tail)


def _source_layer(rows: Sequence[Mapping[str, NumberSource]]) -> dict[str, Any]:
    out = {}
    for name in SOURCE_NAMES:
        hits = [pool_hits(row[name].top(12), row[name].actual_numbers) for row in rows]
        out[name] = hit_summary(hits)
    return dict(sorted(out.items(), key=lambda item: (-float(item[1]["avg_hits"]), item[0])))


def _residual_model_layer(records: Sequence[stage61.Record], rankings: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    hits = [pool_hits(rankings[row.period][:12], row.actual) for row in records]
    return {"top12": hit_summary(hits)}


def _pool_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    baseline = plans["baseline_main_after10"]
    out = {}
    for name, plan_rows in plans.items():
        out[name] = {}
        for size in POOL_SIZES:
            selected = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, plan_rows)]
            base = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, baseline)]
            out[name][str(size)] = {
                "test": hit_summary(selected),
                "baseline_test": hit_summary(base),
                "delta_vs_baseline": stage61._delta(selected, base),
            }
    return {"by_plan": out, "top_deltas": _top_pool_deltas(out)}


def _buy_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    focus = _focus_plans(plans)
    strategies = (
        BuyStrategy("xuan5_fushi_top12", "xuan5", "fushi", lambda plan: fushi(plan.ranking[:12], k=5)),
        BuyStrategy("xuan5_wheel12_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:12], k=5, t=4)),
    )
    rows = {}
    for plan_name in focus:
        for strategy in strategies:
            key = f"{plan_name}::{strategy.name}"
            rows[key] = [ticket_eval(tickets=strategy.build(plan), actual=row.actual, play=strategy.play) for row, plan in zip(records, plans[plan_name])]
    scored = [{"key": key, "test": bet_summary(values)} for key, values in rows.items()]
    scored.sort(key=lambda row: (-float(row["test"]["roi"]), -float(row["test"]["avg_best_hits"]), row["key"]))
    return {"evaluated_plans": list(focus), "top_test_roi": scored}


def _focus_plans(plans: Mapping[str, Sequence[Plan]]) -> tuple[str, ...]:
    wanted = {
        "baseline_main_after10",
        "architecture_residual_after10",
        "organic_balanced_source_after10",
        "organic_purchase_source_after10",
    }
    return tuple(name for name in plans if name in wanted)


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


def _llm_context(
    live_path: Path,
    history_rows: Sequence[stage61.Draw],
    cache: stage69.OrganicCache,
    source_model: SourceModel,
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = _forward_record(live, history_rows)
    sources = _source_row(row, cache, index_override=len(history_rows))
    residual_rank = residual_ml.rank_numbers(source_model.model, sources, source_model.source_names)
    candidate_rows = _candidate_context(row, sources, residual_rank)
    return {
        "target_period": row.period,
        "purpose": "structured prompt context for LLM reasoning; no LLM call was made",
        "source_top16": {name: list(source.ranked_numbers[:16]) for name, source in sources.items()},
        "architecture_residual_top16": list(residual_rank[:16]),
        "candidate_table": candidate_rows[:20],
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


def _candidate_context(
    row: stage61.Record,
    sources: Mapping[str, NumberSource],
    residual_rank: Sequence[int],
) -> list[dict[str, Any]]:
    candidates = tuple(dict.fromkeys((*row.state.positive[:16], *residual_rank[:16])))
    out = []
    for number in candidates:
        positions = {name: _position(source.ranked_numbers, number) for name, source in sources.items()}
        out.append({
            "number": number,
            "main_rank": _position(row.state.positive, number),
            "residual_rank": _position(residual_rank, number),
            "source_top12_count": sum(position <= 12 for position in positions.values()),
            "source_best_rank": min(positions.values()),
            "source_positions": positions,
        })
    return sorted(out, key=lambda item: (item["residual_rank"], -item["source_top12_count"], item["number"]))


def _position(ranking: Sequence[int], number: int) -> int:
    try:
        return tuple(ranking).index(int(number)) + 1
    except ValueError:
        return 81


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    top = payload["pool_layer"]["top_deltas"][:5]
    residual_positive = [
        row for row in top
        if str(row["key"]).startswith("architecture_residual_after10") and float(row["delta"]) > 0
    ]
    return {
        "production_allowed": False,
        "architecture_residual_positive": bool(residual_positive),
        "recommendation": "use enriched sources as shadow SourceSet; do not replace mainline until source-model beats organic sources on purchase and pools",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage71_architecture_source_enrichment_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage71_architecture_source_enrichment_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage71 - Architecture Source Enrichment",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        f"- train/test: `{payload['train_periods']}` / `{payload['test_periods']}`",
        "",
        "## Source Layer Top12",
        "",
    ]
    for name, metric in payload["source_layer"].items():
        lines.append(f"- `{name}` avg `{metric['avg_hits']:.3f}`, ge4 `{metric['ge4']}`, max `{metric['max']}`")
    lines.extend(["", "## Residual Model", "", f"- top12 avg `{payload['residual_model_layer']['top12']['avg_hits']:.3f}`"])
    lines.extend(["", "## Top Pool Deltas", ""])
    for row in payload["pool_layer"]["top_deltas"][:12]:
        lines.append(f"- `{row['key']}` delta `{row['delta']:+.3f}`, test `{row['test_avg']:.3f}` vs `{row['baseline_avg']:.3f}`")
    lines.extend(["", "## Buy Layer", ""])
    for row in payload["buy_layer"]["top_test_roi"][:8]:
        test = row["test"]
        lines.append(f"- `{row['key']}` ROI `{test['roi']:.3f}`, avg `{test['avg_best_hits']:.3f}`, hit4+ `{test['hit4plus_count']}`")
    lines.extend(["", "## LLM Context", "", f"- target_period: `{payload['llm_context']['target_period']}`"])
    for name, values in payload["llm_context"]["source_top16"].items():
        lines.append(f"- `{name}`: `{_fmt(values)}`")
    lines.append(f"- `architecture_residual`: `{_fmt(payload['llm_context']['architecture_residual_top16'])}`")
    return "\n".join(lines) + "\n"


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values)


def _parse_args(argv: Sequence[str] | None = None) -> Stage71Config:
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
    return Stage71Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage71] top pool deltas:")
    for row in result["pool_layer"]["top_deltas"][:5]:
        print(f"  {row['key']}: delta={float(row['delta']):+.3f}")
