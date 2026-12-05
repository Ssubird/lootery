"""Stage77 - organic multi-decision fusion across ranking lines."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.negative_pool_core.common import Plan, complete_ranking, pool_hits
from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage74_diff_number_attribution import run as stage74
from experiments.stage75_swap_budget_optimizer import run as stage75
from experiments.stage76_unified_outlet_optimizer import run as stage76

POOL_SIZES = (12, 20, 30, 40)
RRF_K = 8.0
PROTECTED_PREFIX = 10
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v111_stage77_organic_multi_decision_fusion_20260528"


@dataclass(frozen=True)
class Stage77Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class FusionSpec:
    name: str
    source_plans: tuple[str, ...]
    weights: Mapping[str, float]


def run(config: Stage77Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    split = int(len(records) * stage75.stage73.TRAIN_FRACTION)
    cache = stage75.stage73.stage69.OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    bundle = stage75.stage73._train_rankers(records[:split], cache)
    base_plans = stage75._plan_matrix(records, cache, bundle)
    train_metrics = stage76._all_plan_metrics(records[:split], stage76._slice_plans(base_plans, 0, split))
    specs = _fusion_specs(train_metrics)
    fused_plans = _fused_plan_matrix(records, base_plans, specs)
    train_rows = _score_fusions(records[:split], _slice(fused_plans, 0, split), _slice(base_plans, 0, split))
    test_rows = _score_fusions(records[split:], _slice(fused_plans, split, len(records)), _slice(base_plans, split, len(records)))
    selected = _selected_by_train(train_rows, test_rows, specs)
    payload = {
        "stage": "stage77_organic_multi_decision_fusion",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "valid_lines_should_vote_numbers_into_one_outlet_instead_of_selecting_one_winning_line",
        "config": _config_payload(config),
        "period_count": len(records),
        "train_periods": split,
        "test_periods": len(records) - split,
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "fusion_specs": _spec_payload(specs),
        "top_train": train_rows[:12],
        "top_test": test_rows[:12],
        "selected_by_train": selected,
        "forward": _forward(config.live_forecast_path, history_rows, cache, bundle, selected, specs),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage77Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "fusion_method": "weighted reciprocal rank fusion after top10 protection and dbscan negative gate",
        "rrf_k": RRF_K,
        "pool_sizes": list(POOL_SIZES),
    }


def _fusion_specs(train_metrics: Mapping[str, Mapping[str, Any]]) -> tuple[FusionSpec, ...]:
    return (
        _make_spec("organic_vote_diverse6", _diverse_names(train_metrics, limit=6, family_cap=1), train_metrics),
        _make_spec("organic_vote_diverse8", _diverse_names(train_metrics, limit=8, family_cap=2), train_metrics),
        _make_spec("organic_vote_train10", _top_names(train_metrics, limit=10), train_metrics),
        _make_spec("organic_vote_family_core", _family_core_names(train_metrics), train_metrics),
    )


def _make_spec(name: str, source_plans: Sequence[str], metrics: Mapping[str, Mapping[str, Any]]) -> FusionSpec:
    return FusionSpec(name=name, source_plans=tuple(source_plans), weights=_weights(source_plans, metrics))


def _top_names(metrics: Mapping[str, Mapping[str, Any]], *, limit: int) -> tuple[str, ...]:
    rows = [(name, stage76._prebuy_plan_score(row)) for name, row in metrics.items() if name not in {"baseline_main", "kill_main"}]
    rows.sort(key=lambda item: (-item[1], item[0]))
    return tuple(name for name, _score in rows[:limit])


def _diverse_names(metrics: Mapping[str, Mapping[str, Any]], *, limit: int, family_cap: int) -> tuple[str, ...]:
    rows = [(name, _family(name), stage76._prebuy_plan_score(row)) for name, row in metrics.items() if name not in {"baseline_main", "kill_main"}]
    rows.sort(key=lambda item: (-item[2], item[0]))
    selected: list[str] = []
    family_counts: dict[str, int] = {}
    for name, family, _score in rows:
        if family_counts.get(family, 0) >= family_cap:
            continue
        selected.append(name)
        family_counts[family] = family_counts.get(family, 0) + 1
        if len(selected) == limit:
            return tuple(selected)
    return tuple(selected)


def _family_core_names(metrics: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    families: dict[str, tuple[str, float]] = {}
    for name, row in metrics.items():
        if name in {"baseline_main", "kill_main"}:
            continue
        family = _family(name)
        score = stage76._prebuy_plan_score(row)
        if family not in families or score > families[family][1]:
            families[family] = (name, score)
    return tuple(name for name, _score in sorted(families.values(), key=lambda item: (-item[1], item[0])))


def _weights(source_plans: Sequence[str], metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    raw = {name: stage76._prebuy_plan_score(metrics[name]) for name in source_plans}
    if not raw:
        return {}
    floor = min(raw.values())
    shifted = {name: max(0.2, score - floor + 0.2) for name, score in raw.items()}
    total = sum(shifted.values())
    return {name: round(value / total, 6) for name, value in shifted.items()}


def _family(name: str) -> str:
    return name.split("_insert", 1)[0]


def _fused_plan_matrix(
    records: Sequence[stage61.Record],
    base_plans: Mapping[str, Sequence[Plan]],
    specs: Sequence[FusionSpec],
) -> dict[str, list[Plan]]:
    return {spec.name: [_fused_plan(row, base_plans, spec, index) for index, row in enumerate(records)] for spec in specs}


def _fused_plan(row: stage61.Record, base_plans: Mapping[str, Sequence[Plan]], spec: FusionSpec, index: int) -> Plan:
    source_rows = [base_plans[name][index] for name in spec.source_plans]
    blocked = source_rows[0].negative_pool if source_rows else ()
    prefix = tuple(number for number in row.state.positive[:PROTECTED_PREFIX] if number not in set(blocked))
    scores = _rrf_scores(source_rows, spec.weights, prefix, blocked)
    voted = tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: _number_key(number, scores, row)))
    tail = tuple(number for number in row.state.positive if number not in set(prefix) and number not in set(blocked))
    ranking = complete_ranking(prefix + voted + tail + tuple(blocked))
    return Plan(spec.name, "stage77_organic_fusion", ranking, ranking[:40], blocked)


def _rrf_scores(
    source_rows: Sequence[Plan],
    weights: Mapping[str, float],
    prefix: Sequence[int],
    blocked: Sequence[int],
) -> dict[int, float]:
    excluded = set(prefix) | set(blocked)
    scores = {number: 0.0 for number in stage61.NUMBER_UNIVERSE if number not in excluded}
    for plan in source_rows:
        weight = float(weights.get(plan.name, 0.0))
        for position, number in enumerate(plan.ranking, start=1):
            if number in scores:
                scores[number] += weight / (RRF_K + float(position))
    return scores


def _number_key(number: int, scores: Mapping[int, float], row: stage61.Record) -> tuple[float, float, int]:
    return (-scores.get(number, 0.0), -float(row.state.support[number]), int(number))


def _score_fusions(
    records: Sequence[stage61.Record],
    fused_plans: Mapping[str, Sequence[Plan]],
    base_plans: Mapping[str, Sequence[Plan]],
) -> list[dict[str, Any]]:
    baseline = base_plans["baseline_main"]
    baseline_buy = _buy_proxy(records, baseline)
    rows = []
    for name, plan_rows in fused_plans.items():
        metrics = _fusion_metrics(records, baseline, plan_rows)
        buy = _buy_proxy(records, plan_rows)
        parts = stage76._score_parts(metrics, buy, baseline_buy)
        rows.append(_score_row(name, parts, metrics, buy))
    return sorted(rows, key=lambda row: (-float(row["organic_score"]), row["fusion"]))


def _fusion_metrics(records: Sequence[stage61.Record], baseline: Sequence[Plan], plan_rows: Sequence[Plan]) -> dict[str, Any]:
    pool = {str(size): _pool_delta(records, baseline, plan_rows, size) for size in POOL_SIZES}
    diff = {
        str(size): stage74._plan_pool_attribution(records, baseline, plan_rows, "candidate", size)
        for size in (20, 30, 40)
    }
    return {"pool": pool, "diff": diff}


def _pool_delta(
    records: Sequence[stage61.Record],
    baseline: Sequence[Plan],
    candidate: Sequence[Plan],
    size: int,
) -> dict[str, Any]:
    left = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, candidate)]
    right = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, baseline)]
    return {
        "avg_hits": round(stage61._mean(left), 6),
        "baseline_avg": round(stage61._mean(right), 6),
        "delta": stage61._delta(left, right),
    }


def _buy_proxy(records: Sequence[stage61.Record], plan_rows: Sequence[Plan]) -> dict[str, Any]:
    best_hits = [pool_hits(plan.ranking[:12], row.actual) for row, plan in zip(records, plan_rows)]
    return {
        "period_count": len(best_hits),
        "ticket_count_avg": 132.0,
        "avg_best_hits": round(stage61._mean(best_hits), 6),
        "hit4plus_rate": round(stage61._mean([int(value >= 4) for value in best_hits]), 6),
        "hit5plus_count": sum(value >= 5 for value in best_hits),
        "roi_without_top_prize": 0.0,
    }


def _score_row(name: str, parts: stage76.ScoreParts, metrics: Mapping[str, Any], buy: Mapping[str, Any]) -> dict[str, Any]:
    score = parts.pool + parts.diff + parts.buy - parts.risk_penalty
    return {
        "fusion": name,
        "organic_score": round(score, 6),
        "parts": {field: round(float(getattr(parts, field)), 6) for field in ("pool", "diff", "buy", "risk_penalty")},
        "pool": _pool_summary(metrics),
        "buy": buy,
    }


def _pool_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        size: {
            "avg_hits": row["avg_hits"],
            "baseline_avg": row["baseline_avg"],
            "delta": row["delta"]["mean_diff"],
        }
        for size, row in metrics["pool"].items()
    }


def _selected_by_train(
    train_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
    specs: Sequence[FusionSpec],
) -> dict[str, Any]:
    test_by_name = {row["fusion"]: row for row in test_rows}
    diverse_names = {spec.name for spec in specs if len({_family(name) for name in spec.source_plans}) >= 4}
    eligible = [row for row in train_rows if row["fusion"] in diverse_names]
    top = eligible[0] if eligible else (train_rows[0] if train_rows else None)
    raw_best = train_rows[0] if train_rows else None
    return {
        "constraint": "primary must cover at least four source families before train-score selection",
        "raw_best_train": raw_best,
        "primary_fusion": {"train": top, "test": test_by_name[top["fusion"]]} if top else None,
    }


def _slice(plans: Mapping[str, Sequence[Plan]], start: int, end: int) -> dict[str, tuple[Plan, ...]]:
    return {name: tuple(rows[start:end]) for name, rows in plans.items()}


def _spec_payload(specs: Sequence[FusionSpec]) -> dict[str, Any]:
    return {
        spec.name: {
            "source_plans": list(spec.source_plans),
            "weights": dict(spec.weights),
            "families": sorted({_family(name) for name in spec.source_plans}),
        }
        for spec in specs
    }


def _forward(
    live_path: Path,
    history_rows: Sequence[stage61.Draw],
    cache: stage75.stage73.stage69.OrganicCache,
    bundle: stage75.stage73.RankerBundle,
    selected: Mapping[str, Any],
    specs: Sequence[FusionSpec],
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = stage75.stage73.stage71._forward_record(live, history_rows)
    index = len(history_rows)
    primary = selected["primary_fusion"]["train"]["fusion"] if selected.get("primary_fusion") else "organic_vote_diverse8"
    rankings = {spec.name: _forward_fused_ranking(row, cache, bundle, index, spec) for spec in specs}
    ranking = rankings[primary]
    return {
        "target_period": row.period,
        "primary_fusion": primary,
        "source_plans": list(next(spec.source_plans for spec in specs if spec.name == primary)),
        "source_weights": dict(next(spec.weights for spec in specs if spec.name == primary)),
        "negative_pool": list(stage75.stage73._negative_pool(row, cache, index_override=index)),
        "ranking_top40": list(ranking[:40]),
        "pools": {"top12": list(ranking[:12]), "top20": list(ranking[:20]), "top30": list(ranking[:30]), "top40": list(ranking[:40])},
        "purchase_portfolio": _purchase_portfolio(ranking),
        "supporting_fusions_top20": {name: list(values[:20]) for name, values in rankings.items()},
    }


def _forward_fused_ranking(
    row: stage61.Record,
    cache: stage75.stage73.stage69.OrganicCache,
    bundle: stage75.stage73.RankerBundle,
    index: int,
    spec: FusionSpec,
) -> tuple[int, ...]:
    source_rows = [
        Plan(name, "forward_source", stage75._forward_ranking(name, row, cache, bundle, index), (), ())
        for name in spec.source_plans
    ]
    blocked = stage75.stage73._negative_pool(row, cache, index_override=index)
    prefix = tuple(number for number in row.state.positive[:PROTECTED_PREFIX] if number not in set(blocked))
    weights = spec.weights or {plan.name: round(1.0 / len(source_rows), 6) for plan in source_rows}
    scores = _rrf_scores(source_rows, weights, prefix, blocked)
    voted = tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: _number_key(number, scores, row)))
    tail = tuple(number for number in row.state.positive if number not in set(prefix) and number not in set(blocked))
    return complete_ranking(prefix + voted + tail + tuple(blocked))


def _purchase_portfolio(ranking: Sequence[int]) -> dict[str, Any]:
    wheel10 = stage76._purchase_payload("xuan5_wheel10_bao4", ranking)
    wheel12 = stage76._purchase_payload("xuan5_wheel12_bao4", ranking)
    return {
        "core": wheel10,
        "expanded": wheel12,
        "total_ticket_count_if_both_used": int(wheel10["ticket_count"]) + int(wheel12["ticket_count"]),
    }


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    primary = payload["selected_by_train"]["primary_fusion"]
    return {
        "production_allowed": False,
        "organic_fusion_key": primary["train"]["fusion"] if primary else None,
        "train_score": primary["train"]["organic_score"] if primary else None,
        "test_score": primary["test"]["organic_score"] if primary else None,
        "recommendation": "shadow_validate_as_multi_source_fused_exit_not_single_line_selection",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage77_organic_multi_decision_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage77_organic_multi_decision_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage77 - Organic Multi-Decision Fusion",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        f"- train/test: `{payload['train_periods']}` / `{payload['test_periods']}`",
        "- method: weighted number-level RRF voting from multiple source plans; not winner-take-all.",
        "",
        "## Fusion Specs",
        "",
    ]
    for name, spec in payload["fusion_specs"].items():
        lines.append(f"- `{name}` families `{', '.join(spec['families'])}` sources `{', '.join(spec['source_plans'])}`")
    lines.extend(["", "## Top Train Organic Scores", ""])
    for row in payload["top_train"][:8]:
        lines.append(_score_line(row))
    lines.extend(["", "## Top Test Organic Scores", ""])
    for row in payload["top_test"][:8]:
        lines.append(_score_line(row))
    primary = payload["selected_by_train"]["primary_fusion"]
    if primary:
        lines.extend(["", "## Selected By Train", ""])
        lines.append(f"- constraint: `{payload['selected_by_train']['constraint']}`")
        raw = payload["selected_by_train"]["raw_best_train"]
        lines.append(f"- raw_best_train: `{raw['fusion']}` score `{raw['organic_score']:+.3f}`")
        lines.append(f"- `{primary['train']['fusion']}` train `{primary['train']['organic_score']:+.3f}` -> test `{primary['test']['organic_score']:+.3f}`")
    lines.extend(["", "## Forward Fusion", "", f"- target_period: `{payload['forward']['target_period']}`"])
    lines.append(f"- primary_fusion: `{payload['forward']['primary_fusion']}`")
    lines.append(f"- source_plans: `{', '.join(payload['forward']['source_plans'])}`")
    lines.append(f"- negative_pool: `{_fmt(payload['forward']['negative_pool'])}`")
    for name, values in payload["forward"]["pools"].items():
        lines.append(f"- `{name}`: `{_fmt(values)}`")
    portfolio = payload["forward"]["purchase_portfolio"]
    lines.append(f"- purchase core `{portfolio['core']['name']}` tickets `{portfolio['core']['ticket_count']}`")
    lines.append(f"- purchase expanded `{portfolio['expanded']['name']}` tickets `{portfolio['expanded']['ticket_count']}`")
    return "\n".join(lines) + "\n"


def _score_line(row: Mapping[str, Any]) -> str:
    parts = row["parts"]
    return (
        f"- `{row['fusion']}` score `{row['organic_score']:+.3f}` "
        f"(pool `{parts['pool']:+.3f}`, diff `{parts['diff']:+.3f}`, buy `{parts['buy']:+.3f}`)"
    )


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values) if values else "-"


def _parse_args(argv: Sequence[str] | None = None) -> Stage77Config:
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
    return Stage77Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    primary = result["selected_by_train"]["primary_fusion"]
    print("[stage77] organic fused outlet:")
    print(f"  {primary['train']['fusion']}: train={primary['train']['organic_score']:+.3f} test={primary['test']['organic_score']:+.3f}")
