"""Stage76 - unified outlet score across ranking, diff attribution, and buying."""

from __future__ import annotations

import argparse
import json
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
    pool_hits,
)
from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage74_diff_number_attribution import run as stage74
from experiments.stage75_swap_budget_optimizer import run as stage75

POOL_WEIGHTS = {"12": 0.10, "20": 0.25, "30": 0.35, "40": 0.30}
DIFF_WEIGHTS = {"20": 0.30, "30": 0.40, "40": 0.30}
CANDIDATE_PLAN_LIMIT = 12
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v110_stage76_unified_outlet_20260527"


@dataclass(frozen=True)
class Stage76Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class ScoreParts:
    pool: float
    diff: float
    buy: float
    risk_penalty: float


def run(config: Stage76Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    split = int(len(records) * stage75.stage73.TRAIN_FRACTION)
    cache = stage75.stage73.stage69.OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    bundle = stage75.stage73._train_rankers(records[:split], cache)
    plans = stage75._plan_matrix(records, cache, bundle)
    strategies = _buy_strategies()
    train_slice = _slice_plans(plans, 0, split)
    test_slice = _slice_plans(plans, split, len(records))
    train_plan_metrics = _all_plan_metrics(records[:split], train_slice)
    test_plan_metrics = _all_plan_metrics(records[split:], test_slice)
    candidate_plans = _candidate_plan_names(train_plan_metrics)
    train_scores = _score_rows(records[:split], train_slice, strategies, train_plan_metrics, candidate_plans)
    test_scores = _score_rows(records[split:], test_slice, strategies, test_plan_metrics, candidate_plans)
    selected = _selected_rows(train_scores, test_scores)
    payload = {
        "stage": "stage76_unified_outlet_optimizer",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "ranking_lines_and_purchase_lines_should_share_one_robust_outlet_score",
        "config": _config_payload(config),
        "period_count": len(records),
        "train_periods": split,
        "test_periods": len(records) - split,
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "score_definition": _score_definition(),
        "candidate_plans": candidate_plans,
        "top_train": train_scores[:20],
        "top_test": test_scores[:20],
        "selected_by_train": selected,
        "forward": _forward(config.live_forecast_path, history_rows, cache, bundle, selected),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage76Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "negative_gate": f"dbscan_hot_exclude{stage75.stage73.NEGATIVE_SIZE}_p{stage75.stage73.PROTECTED_PREFIX}",
        "pool_weights": POOL_WEIGHTS,
        "diff_weights": DIFF_WEIGHTS,
    }


def _score_definition() -> dict[str, Any]:
    return {
        "name": "Unified Action Score",
        "formula": "pool_component + diff_component + buy_component - risk_penalty",
        "pool_component": "weighted pool hit delta vs baseline across pool12/20/30/40",
        "diff_component": "weighted added-minus-removed hit attribution for pool20/30/40",
        "buy_component": "purchase proxy: avg best-hit delta, hit4+ rate delta, and hit5+ rate delta",
        "risk_penalty": "ticket volume penalty",
        "note": "train score selects the outlet; test score is diagnostic only",
        "candidate_plan_limit": CANDIDATE_PLAN_LIMIT,
    }


def _buy_strategies() -> tuple[BuyStrategy, ...]:
    return (
        BuyStrategy("xuan5_wheel10_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:10], k=5, t=4)),
        BuyStrategy("xuan5_wheel12_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:12], k=5, t=4)),
    )


def _slice_plans(plans: Mapping[str, Sequence[Plan]], start: int, end: int) -> dict[str, tuple[Plan, ...]]:
    return {name: tuple(plan_rows[start:end]) for name, plan_rows in plans.items()}


def _score_rows(
    records: Sequence[stage61.Record],
    plans: Mapping[str, Sequence[Plan]],
    strategies: Sequence[BuyStrategy],
    plan_metrics: Mapping[str, Mapping[str, Any]],
    candidate_plans: Sequence[str],
) -> list[dict[str, Any]]:
    focused_plans = {name: plans[name] for name in candidate_plans}
    buy_rows = _buy_rows(records, focused_plans, strategies)
    rows = []
    for plan_name in candidate_plans:
        metrics = plan_metrics[plan_name]
        for strategy in strategies:
            key = f"{plan_name}::{strategy.name}"
            parts = _score_parts(metrics, buy_rows[key], buy_rows[f"baseline_main::{strategy.name}"])
            rows.append(_score_row(plan_name, strategy.name, parts, metrics, buy_rows[key]))
    return sorted(rows, key=lambda row: (-float(row["unified_score"]), row["key"]))


def _all_plan_metrics(
    records: Sequence[stage61.Record],
    plans: Mapping[str, Sequence[Plan]],
) -> dict[str, dict[str, Any]]:
    baseline = plans["baseline_main"]
    return {name: _plan_metrics(records, baseline, plan_rows) for name, plan_rows in plans.items()}


def _candidate_plan_names(metrics: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    scored = [
        (name, _prebuy_plan_score(row))
        for name, row in metrics.items()
        if name != "baseline_main"
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    selected = ["baseline_main"]
    selected.extend(name for name, _score in scored[:CANDIDATE_PLAN_LIMIT])
    return tuple(selected)


def _prebuy_plan_score(metrics: Mapping[str, Any]) -> float:
    pool = sum(float(metrics["pool"][size]["delta"]["mean_diff"]) * weight for size, weight in POOL_WEIGHTS.items())
    diff = sum(float(metrics["diff"][size]["avg_net_hits"]) * weight for size, weight in DIFF_WEIGHTS.items())
    return pool + diff


def _plan_metrics(
    records: Sequence[stage61.Record],
    baseline: Sequence[Plan],
    candidate: Sequence[Plan],
) -> dict[str, Any]:
    pool = {}
    for size in POOL_WEIGHTS:
        pool[size] = _pool_delta(records, baseline, candidate, int(size))
    diff = {
        size: stage74._plan_pool_attribution(records, baseline, candidate, "candidate", int(size))
        for size in DIFF_WEIGHTS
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


def _buy_rows(
    records: Sequence[stage61.Record],
    plans: Mapping[str, Sequence[Plan]],
    strategies: Sequence[BuyStrategy],
) -> dict[str, dict[str, Any]]:
    rows = {}
    for plan_name, plan_rows in plans.items():
        for strategy in strategies:
            key = f"{plan_name}::{strategy.name}"
            rows[key] = _buy_proxy_summary(records, plan_rows, strategy)
    return rows


def _buy_proxy_summary(
    records: Sequence[stage61.Record],
    plan_rows: Sequence[Plan],
    strategy: BuyStrategy,
) -> dict[str, Any]:
    pool_size = _strategy_pool_size(strategy.name)
    best_hits = [pool_hits(plan.ranking[:pool_size], row.actual) for row, plan in zip(records, plan_rows)]
    ticket_count = _ticket_count(strategy, pool_size)
    return {
        "period_count": len(best_hits),
        "ticket_count_avg": float(ticket_count),
        "avg_best_hits": round(stage61._mean(best_hits), 6),
        "hit4plus_rate": round(stage61._mean([int(value >= 4) for value in best_hits]), 6),
        "hit5plus_count": sum(value >= 5 for value in best_hits),
        "roi_without_top_prize": 0.0,
    }


def _strategy_pool_size(strategy_name: str) -> int:
    if "top10" in strategy_name or "wheel10" in strategy_name:
        return 10
    return 12


def _ticket_count(strategy: BuyStrategy, pool_size: int) -> int:
    ranking = tuple(range(1, 81))
    plan = Plan("count_probe", "unified", ranking, ranking[:40], ())
    return len(strategy.build(plan))


def _score_parts(metrics: Mapping[str, Any], buy: Mapping[str, Any], baseline_buy: Mapping[str, Any]) -> ScoreParts:
    pool = sum(float(metrics["pool"][size]["delta"]["mean_diff"]) * weight for size, weight in POOL_WEIGHTS.items())
    diff = sum(float(metrics["diff"][size]["avg_net_hits"]) * weight for size, weight in DIFF_WEIGHTS.items())
    buy_score = _buy_component(buy, baseline_buy)
    risk = _risk_penalty(buy)
    return ScoreParts(pool=pool, diff=diff, buy=buy_score, risk_penalty=risk)


def _buy_component(buy: Mapping[str, Any], baseline: Mapping[str, Any]) -> float:
    avg_best_delta = float(buy["avg_best_hits"]) - float(baseline["avg_best_hits"])
    hit4_delta = float(buy["hit4plus_rate"]) - float(baseline["hit4plus_rate"])
    hit5_delta = float(buy["hit5plus_count"]) / max(1.0, float(buy["period_count"]))
    base_hit5 = float(baseline["hit5plus_count"]) / max(1.0, float(baseline["period_count"]))
    return 0.45 * avg_best_delta + 1.25 * hit4_delta + 0.15 * (hit5_delta - base_hit5)


def _risk_penalty(buy: Mapping[str, Any]) -> float:
    volume_penalty = max(0.0, float(buy["ticket_count_avg"]) - 132.0) / 4000.0
    return volume_penalty


def _score_row(
    plan_name: str,
    strategy_name: str,
    parts: ScoreParts,
    metrics: Mapping[str, Any],
    buy: Mapping[str, Any],
) -> dict[str, Any]:
    score = parts.pool + parts.diff + parts.buy - parts.risk_penalty
    return {
        "key": f"{plan_name}::{strategy_name}",
        "plan": plan_name,
        "buy_strategy": strategy_name,
        "unified_score": round(score, 6),
        "parts": {name: round(float(getattr(parts, name)), 6) for name in ("pool", "diff", "buy", "risk_penalty")},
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


def _selected_rows(train_scores: Sequence[Mapping[str, Any]], test_scores: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    test_by_key = {row["key"]: row for row in test_scores}
    selected = []
    for row in train_scores:
        if row["plan"] == "baseline_main":
            continue
        selected.append({"train": row, "test": test_by_key[row["key"]]})
        if len(selected) == 5:
            break
    return {"top5": selected, "primary": selected[0] if selected else None}


def _forward(
    live_path: Path,
    history_rows: Sequence[stage61.Draw],
    cache: stage75.stage73.stage69.OrganicCache,
    bundle: stage75.stage73.RankerBundle,
    selected: Mapping[str, Any],
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = stage75.stage73.stage71._forward_record(live, history_rows)
    index = len(history_rows)
    primary = selected["primary"]["train"] if selected.get("primary") else {"plan": "baseline_main", "buy_strategy": "xuan5_wheel12_bao4"}
    plan = stage75._forward_ranking(str(primary["plan"]), row, cache, bundle, index)
    return {
        "target_period": row.period,
        "primary_plan": primary["plan"],
        "primary_buy_strategy": primary["buy_strategy"],
        "negative_pool": list(stage75.stage73._negative_pool(row, cache, index_override=index)),
        "ranking_top40": list(plan[:40]),
        "pools": {"top12": list(plan[:12]), "top20": list(plan[:20]), "top30": list(plan[:30]), "top40": list(plan[:40])},
        "purchase": _purchase_payload(str(primary["buy_strategy"]), plan),
    }


def _purchase_payload(strategy_name: str, ranking: Sequence[int]) -> dict[str, Any]:
    strategy = {item.name: item for item in _buy_strategies()}[strategy_name]
    plan = Plan("forward", "unified", tuple(ranking), tuple(ranking[:40]), ())
    tickets = strategy.build(plan)
    return {
        "name": strategy.name,
        "play": strategy.play,
        "form": strategy.form,
        "ticket_count": len(tickets),
        "tickets_sample": [list(ticket) for ticket in tickets[:30]],
    }


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    primary = payload["selected_by_train"]["primary"]
    return {
        "production_allowed": False,
        "unified_primary_key": primary["train"]["key"] if primary else None,
        "train_score": primary["train"]["unified_score"] if primary else None,
        "test_score": primary["test"]["unified_score"] if primary else None,
        "recommendation": "use_as_single_shadow_exit_until_live_rolling_validation_confirms_score_stability",
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage76_unified_outlet_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage76_unified_outlet_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage76 - Unified Outlet Optimizer",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        f"- train/test: `{payload['train_periods']}` / `{payload['test_periods']}`",
        "",
        "## Score Definition",
        "",
        f"- formula: `{payload['score_definition']['formula']}`",
        "- selection: train score selects primary; test score is diagnostic.",
        "",
        "## Top Train Unified Scores",
        "",
    ]
    for row in payload["top_train"][:10]:
        lines.append(_score_line(row))
    lines.extend(["", "## Top Test Unified Scores", ""])
    for row in payload["top_test"][:10]:
        lines.append(_score_line(row))
    lines.extend(["", "## Selected By Train", ""])
    for item in payload["selected_by_train"]["top5"]:
        lines.append(f"- `{item['train']['key']}` train `{item['train']['unified_score']:+.3f}` -> test `{item['test']['unified_score']:+.3f}`")
    lines.extend(["", "## Forward Primary", "", f"- target_period: `{payload['forward']['target_period']}`"])
    lines.append(f"- primary: `{payload['forward']['primary_plan']}::{payload['forward']['primary_buy_strategy']}`")
    lines.append(f"- negative_pool: `{_fmt(payload['forward']['negative_pool'])}`")
    for name, values in payload["forward"]["pools"].items():
        lines.append(f"- `{name}`: `{_fmt(values)}`")
    lines.append(f"- purchase `{payload['forward']['purchase']['name']}` tickets `{payload['forward']['purchase']['ticket_count']}`")
    return "\n".join(lines) + "\n"


def _score_line(row: Mapping[str, Any]) -> str:
    parts = row["parts"]
    return (
        f"- `{row['key']}` score `{row['unified_score']:+.3f}` "
        f"(pool `{parts['pool']:+.3f}`, diff `{parts['diff']:+.3f}`, "
        f"buy `{parts['buy']:+.3f}`, risk `-{parts['risk_penalty']:.3f}`)"
    )


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values) if values else "-"


def _parse_args(argv: Sequence[str] | None = None) -> Stage76Config:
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
    return Stage76Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage76] primary unified outlet:")
    primary = result["selected_by_train"]["primary"]
    print(f"  {primary['train']['key']}: train={primary['train']['unified_score']:+.3f} test={primary['test']['unified_score']:+.3f}")
