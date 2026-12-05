"""Stage63 - connect Stage62 neg10 to architecture and wheeling strategies."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.roi import BASE_STAKE, expand_dantuo

from co_data_mingpan.optimization.cover_design import greedy_cover_tickets
from co_data_mingpan.negative_pool_core.common import (
    BuyStrategy,
    Plan,
    bet_summary,
    buy_strategies,
    complete_ranking,
    fushi,
    hit_summary,
    pool_hits,
    ticket_eval,
)
from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage62_negative_risk_model import run as stage62

TRAIN_FRACTION = 0.5
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v97_stage63_negative_wheeling_integration_20260526"


@dataclass(frozen=True)
class Stage63Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


@dataclass(frozen=True)
class PlanBuilder:
    name: str
    family: str
    build: Callable[[int, stage61.Record, Sequence[stage61.Record], stage62.RiskCache], Plan]


def run(config: Stage63Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    plan_builders = _plan_builders()
    strategies = _strategies()
    plan_cache = _plan_cache(records, plan_builders)
    payload = {
        "stage": "stage63_negative_wheeling_integration",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "stage62_neg10_can_improve_downstream_wheeling_and_purchase_metrics",
        "config": _config_payload(config),
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "pool_layer": _pool_layer(records, plan_cache),
        "buy_layer": _buy_layer(records, plan_cache, strategies),
        "forward": _forward(config.live_forecast_path, history_rows, records, plan_builders, strategies),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage63Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "train_fraction": TRAIN_FRACTION,
        "integration_mode": "shadow_only",
    }


def _plan_builders() -> list[PlanBuilder]:
    selectors = {selector.name: selector for selector in stage62._selectors()}
    return [
        PlanBuilder("baseline_positive", "baseline", _baseline_plan),
        PlanBuilder(
            "neg10_recent30_hot_pruned",
            "stage62_candidate",
            _pruned_builder(selectors["recent30_hot10"]),
        ),
        PlanBuilder(
            "neg10_risk120_a50_pruned",
            "target_encoded_shadow",
            _pruned_builder(selectors["risk10_w120_a50"]),
        ),
        PlanBuilder(
            "neg10_exclude_last_pruned",
            "stable_filter_shadow",
            _pruned_builder(selectors["anti10_exclude_last"]),
        ),
    ]


def _baseline_plan(
    index: int,
    row: stage61.Record,
    records: Sequence[stage61.Record],
    cache: stage62.RiskCache,
) -> Plan:
    ranking = complete_ranking(row.state.positive)
    return Plan(
        name="baseline_positive",
        family="baseline",
        ranking=ranking,
        big_pool=ranking[:40],
        negative_pool=(),
    )


def _pruned_builder(selector: stage62.Selector) -> Callable[[int, stage61.Record, Sequence[stage61.Record], stage62.RiskCache], Plan]:
    def build(index: int, row: stage61.Record, records: Sequence[stage61.Record], cache: stage62.RiskCache) -> Plan:
        negative = tuple(selector.build(index, row, records, cache))
        blocked = set(negative)
        ranking = complete_ranking(tuple(number for number in row.state.positive if number not in blocked) + negative)
        return Plan(
            name=f"{selector.name}_pruned",
            family=selector.family,
            ranking=ranking,
            big_pool=ranking[:40],
            negative_pool=negative,
        )

    return build


def _plan_cache(records: Sequence[stage61.Record], builders: Sequence[PlanBuilder]) -> dict[str, list[Plan]]:
    risk_cache = stage62.RiskCache(records)
    return {
        builder.name: [builder.build(index, row, records, risk_cache) for index, row in enumerate(records)]
        for builder in builders
    }


def _strategies() -> list[BuyStrategy]:
    return buy_strategies() + [
        BuyStrategy("xuan5_fushi_top12", "xuan5", "fushi", lambda plan: fushi(plan.ranking[:12], k=5)),
        BuyStrategy("xuan5_wheel12_bao4", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:12], k=5, t=4)),
        BuyStrategy("xuan5_wheel12_bao3", "xuan5", "wheel", lambda plan: greedy_cover_tickets(plan.ranking[:12], k=5, t=3)),
        BuyStrategy("xuan5_dan_wheel_2dan10tuo_bao2", "xuan5", "dan_wheel", _dan_wheel_2dan10tuo),
    ]


def _dan_wheel_2dan10tuo(plan: Plan) -> list[tuple[int, ...]]:
    dan = tuple(plan.ranking[:2])
    tuo = tuple(plan.ranking[2:12])
    return [tuple(sorted((*dan, *ticket))) for ticket in greedy_cover_tickets(tuo, k=3, t=2)]


def _pool_layer(records: Sequence[stage61.Record], plan_cache: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    hits: dict[str, dict[str, list[int]]] = {name: {"20": [], "30": [], "40": []} for name in plan_cache}
    for name, plans in plan_cache.items():
        for row, plan in zip(records, plans):
            for size in (20, 30, 40):
                hits[name][str(size)].append(pool_hits(plan.ranking[:size], row.actual))
    return {
        "full": {name: {size: hit_summary(values) for size, values in by_size.items()} for name, by_size in hits.items()},
        "split_validation": _pool_split(hits),
        "delta_vs_baseline": _pool_deltas(hits),
    }


def _pool_split(hits: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    split_index = int(len(next(iter(next(iter(hits.values())).values()))) * TRAIN_FRACTION)
    out: dict[str, Any] = {"train_periods": split_index, "by_pool_size": {}}
    for size in ("20", "30", "40"):
        candidates = list(hits)
        best = max(candidates, key=lambda name: stage61._mean(hits[name][size][:split_index]))
        baseline = hits["baseline_positive"][size][split_index:]
        selected = hits[best][size][split_index:]
        out["by_pool_size"][size] = {
            "selected": best,
            "test": hit_summary(selected),
            "baseline_test": hit_summary(baseline),
            "delta_vs_baseline": stage61._delta(selected, baseline),
        }
    return out


def _pool_deltas(hits: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, by_size in hits.items():
        if name == "baseline_positive":
            continue
        out[name] = {
            size: stage61._delta(values, hits["baseline_positive"][size])
            for size, values in by_size.items()
        }
    return out


def _buy_layer(
    records: Sequence[stage61.Record],
    plan_cache: Mapping[str, Sequence[Plan]],
    strategies: Sequence[BuyStrategy],
) -> dict[str, Any]:
    rows = _buy_rows(records, plan_cache, strategies)
    return {
        "full": {key: bet_summary(values) for key, values in rows.items()},
        "split_validation": _buy_split(rows),
        "paired_vs_baseline": _paired_vs_baseline(rows),
        "top_by_test_roi": _top_by_test(rows, metric="roi"),
        "top_wheeling_by_test_roi": _top_by_test(rows, metric="roi", forms={"wheel", "dan_wheel"}),
    }


def _buy_rows(
    records: Sequence[stage61.Record],
    plan_cache: Mapping[str, Sequence[Plan]],
    strategies: Sequence[BuyStrategy],
) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {}
    for plan_name, plans in plan_cache.items():
        for strategy in strategies:
            key = f"{plan_name}::{strategy.name}"
            rows[key] = [
                ticket_eval(tickets=strategy.build(plan), actual=row.actual, play=strategy.play)
                for row, plan in zip(records, plans)
            ]
    return rows


def _buy_split(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    split_index = int(len(next(iter(rows.values()))) * TRAIN_FRACTION)
    scored = []
    for key, values in rows.items():
        train = bet_summary(values[:split_index])
        test = bet_summary(values[split_index:])
        scored.append({"key": key, "train": train, "test": test})
    scored.sort(key=lambda row: (-float(row["train"]["roi"]), -float(row["train"]["hit4plus_rate"]), row["key"]))
    return {"train_periods": split_index, "test_periods": len(next(iter(rows.values()))) - split_index, "top_train": scored[:25]}


def _paired_vs_baseline(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    split_index = int(len(next(iter(rows.values()))) * TRAIN_FRACTION)
    out: dict[str, Any] = {}
    for key, values in rows.items():
        plan_name, strategy = key.split("::", 1)
        if plan_name == "baseline_positive":
            continue
        base_key = f"baseline_positive::{strategy}"
        out[key] = _paired_delta(values[split_index:], rows[base_key][split_index:])
    return out


def _paired_delta(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    net_diffs = [float(a["net_profit"]) - float(b["net_profit"]) for a, b in zip(left, right)]
    best_diffs = [int(a["best_hits"]) - int(b["best_hits"]) for a, b in zip(left, right)]
    return {
        "mean_net_delta": round(stage61._mean(net_diffs), 6),
        "total_net_delta": round(sum(net_diffs), 4),
        "left_better_net": sum(diff > 0 for diff in net_diffs),
        "equal_net": sum(diff == 0 for diff in net_diffs),
        "right_better_net": sum(diff < 0 for diff in net_diffs),
        "avg_best_hits_delta": round(stage61._mean(best_diffs), 6),
        "hit4plus_delta": sum(int(a["hit4plus"]) for a in left) - sum(int(b["hit4plus"]) for b in right),
    }


def _top_by_test(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    metric: str,
    forms: set[str] | None = None,
) -> list[dict[str, Any]]:
    split_index = int(len(next(iter(rows.values()))) * TRAIN_FRACTION)
    summaries = []
    for key, values in rows.items():
        form = _strategy_name(key).split("_", 2)[1] if "_wheel" not in key else "wheel"
        if forms and not _matches_form(key, forms):
            continue
        summaries.append({"key": key, **bet_summary(values[split_index:])})
    return sorted(summaries, key=lambda row: (-float(row[metric]), -float(row["avg_best_hits"]), row["key"]))[:20]


def _strategy_name(key: str) -> str:
    return key.split("::", 1)[1]


def _matches_form(key: str, forms: set[str]) -> bool:
    name = _strategy_name(key)
    if "dan_wheel" in name:
        return "dan_wheel" in forms
    if "wheel" in name:
        return "wheel" in forms
    return False


def _forward(
    path: Path,
    history_rows: Sequence[stage61.Draw],
    records: Sequence[stage61.Record],
    builders: Sequence[PlanBuilder],
    strategies: Sequence[BuyStrategy],
) -> dict[str, Any]:
    live = json.loads(path.read_text(encoding="utf-8"))
    record = _forward_record(live, history_rows)
    records_with_live = tuple(records) + (record,)
    cache = stage62.RiskCache(records_with_live)
    index = len(records)
    plans = {builder.name: builder.build(index, record, records_with_live, cache) for builder in builders}
    return {
        "target_period": record.period,
        "plans": {name: _forward_plan(plan, strategies) for name, plan in plans.items()},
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


def _forward_plan(plan: Plan, strategies: Sequence[BuyStrategy]) -> dict[str, Any]:
    focus = {"xuan5_wheel10_bao4", "xuan5_wheel12_bao4", "xuan5_dan_wheel_2dan8tuo_bao2", "xuan5_dan_wheel_2dan10tuo_bao2"}
    return {
        "family": plan.family,
        "negative_pool": list(plan.negative_pool),
        "ranking_top20": list(plan.ranking[:20]),
        "purchase_examples": [_purchase_payload(strategy, plan) for strategy in strategies if strategy.name in focus],
    }


def _purchase_payload(strategy: BuyStrategy, plan: Plan) -> dict[str, Any]:
    tickets = strategy.build(plan)
    payload: dict[str, Any] = {
        "name": strategy.name,
        "play": strategy.play,
        "form": strategy.form,
        "ticket_count": len(tickets),
        "stake": float(BASE_STAKE * len(tickets)),
    }
    if len(tickets) <= 120:
        payload["tickets"] = [list(ticket) for ticket in tickets]
    else:
        payload["ticket_sample"] = [list(ticket) for ticket in tickets[:30]]
    return payload


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    paired = payload["buy_layer"]["paired_vs_baseline"]
    promoted = [
        key for key, row in paired.items()
        if ("wheel" in key and float(row["mean_net_delta"]) > 0 and int(row["hit4plus_delta"]) >= 0)
    ]
    return {
        "production_allowed": False,
        "shadow_candidate_keys": promoted[:10],
        "integration_recommendation": _integration_recommendation(promoted),
    }


def _integration_recommendation(promoted: Sequence[str]) -> str:
    if promoted:
        return "add_stage62_neg10_as_shadow_ranking_source_for_stage57_forward_only"
    return "keep_stage62_neg10_as_pool_monitor_do_not_promote_to_purchase"


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage63_negative_wheeling_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage63_negative_wheeling_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage63 - Negative Pool Wheeling Integration", "", f"- generated_at: `{payload['generated_at']}`"]
    lines += [f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})", ""]
    lines += ["## Pool Layer", "", "| pool | selected | test avg | baseline avg | delta |", "|---|---|---:|---:|---:|"]
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        lines.append(
            f"| {size} | {row['selected']} | {row['test']['avg_hits']:.3f} | "
            f"{row['baseline_test']['avg_hits']:.3f} | {row['delta_vs_baseline']['mean_diff']:+.3f} |"
        )
    lines += ["", "## Top Wheeling Test ROI", ""]
    for row in payload["buy_layer"]["top_wheeling_by_test_roi"][:10]:
        lines.append(f"- `{row['key']}` ROI `{row['roi']:.3f}`, hit4+ `{row['hit4plus_count']}`, avg best `{row['avg_best_hits']:.3f}`")
    lines += ["", "## Forward Neg-Aware Wheeling", "", f"- target_period: `{payload['forward']['target_period']}`"]
    for name, plan in payload["forward"]["plans"].items():
        if name == "baseline_positive":
            continue
        lines.append(f"- `{name}` neg `{_fmt(plan['negative_pool'])}` top20 `{_fmt(plan['ranking_top20'])}`")
    lines += ["", "## Integration Design", ""]
    lines += [
        "- keep production main recommendation unchanged;",
        "- add Stage62 neg10 as a shadow ranking source: `positive_minus_neg10`;",
        "- feed that source into Stage57 forward and purchase cards only after this shadow report exists;",
        "- display the negative pool, removed numbers, ticket count, and stake beside each wheeling plan;",
        "- require future rolling/live validation before replacing any existing Stage57 recommendation.",
    ]
    return "\n".join(lines).rstrip() + "\n"


def _fmt(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def _parse_args(argv: Sequence[str] | None = None) -> Stage63Config:
    parser = argparse.ArgumentParser(description="Stage63 negative wheeling integration")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument("--live-forecast", type=Path, default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    return Stage63Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(_parse_args(argv))
    print("[stage63] pool split:")
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        print(f"  pool{size}: {row['selected']} delta={row['delta_vs_baseline']['mean_diff']:+.3f}")
    print("[stage63] top wheeling:")
    for row in payload["buy_layer"]["top_wheeling_by_test_roi"][:5]:
        print(f"  {row['key']}: roi={row['roi']:+.3f} hit4+={row['hit4plus_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
