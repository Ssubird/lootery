"""Stage102 - audit DBSCAN negative space as a reverse-pool gate.

This stage deliberately stays out of the buy/ROI layer.  It asks whether the
Stage72 DBSCAN negative pool can improve Stage101 reverse ticket pools after a
strict period alignment.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.negative_pool_core import exclusion as stage72
from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage101_reverse_ticket_pool_hit_rate import run as s101
from experiments.stage102_dbscan_reverse_pool_gate.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v136_stage102_dbscan_reverse_pool_gate_20260601"
DEFAULT_STAGE39 = ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json"
DEFAULT_LIVE = ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json"
NEGATIVE_SIZE = 6
PROTECTED_PREFIX = 10
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 102
BLOCK_SIZE = 60
FOCUS_BASES = ("yield_fill15", "jackpot_fill15", "dual_fill15", "dual_fill20")
BASELINE_POOLS = ("yield_ticket_pool", "jackpot_ticket_pool", "dual_ticket_union", *FOCUS_BASES)
GATE_SPECS = (
    "fill_exclude6",
    "budget_refill2",
    "budget_refill4",
    "hard_refill6",
)


@dataclass(frozen=True)
class Stage102Config:
    history_path: Path = s101.s88.DEFAULT_HISTORY
    predict_path: Path = s101.s88.DEFAULT_PREDICT
    stage39_report_path: Path = DEFAULT_STAGE39
    live_forecast_path: Path = DEFAULT_LIVE
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = s101.s88.EVAL_PERIODS
    train_window: int = s101.s100.s90.TRAIN_WINDOW


@dataclass(frozen=True)
class NegativeContext:
    history_rows: tuple[stage61.Draw, ...]
    records: tuple[stage61.Record, ...]
    split_periods: frozenset[str]
    negative_by_period: Mapping[str, tuple[int, ...]]
    forward_negative: Mapping[str, Any]


@dataclass(frozen=True)
class GateRequest:
    base_name: str
    core_name: str
    action_family: str
    target: int


def run(config: Stage102Config) -> dict[str, Any]:
    with s101.s100.full_play_space():
        context = build_stage101_context(config)
        negative = negative_context(config)
        rows = gated_rows(context, negative.negative_by_period)
        payload = payload_for(config, context, negative, rows)
    write_outputs(payload, config.output_dir)
    return payload


def build_stage101_context(config: Stage102Config) -> s101.StageContext:
    stage101_config = s101.Stage101Config(
        history_path=config.history_path,
        predict_path=config.predict_path,
        output_dir=config.output_dir,
        eval_periods=config.eval_periods,
        train_window=config.train_window,
    )
    data, _ = s101.s100.s90.build_data(stage101_config)
    stage = s101.s100.StageContext(
        config=stage101_config,
        data=data,
        eval_positions=s101.eval_positions(data, stage101_config),
        indices=s101.s100.s98.action_indices_by_play(data),
        stat_cache=s101.s94.build_cache(data),
        tail_cache=s101.s100.build_tail_cache(data),
        yield_rule=s101.s94.rules()[s101.s100.PRIMARY_RULE_INDEX],
    )
    return s101.StageContext(stage101_config, stage, s101.ranking_cache(stage))


def negative_context(config: Stage102Config) -> NegativeContext:
    history_rows = tuple(stage61._load_history_rows(config.history_path))
    records = tuple(stage61._load_records(config.stage39_report_path, history_rows))
    cache = stage72.stage71.stage69.OrganicCache(
        history_rows,
        {row.period: index for index, row in enumerate(history_rows)},
    )
    negative_by_period = {row.period: dbscan_negative_pool(row, cache) for row in records}
    split = int(len(records) * stage72.TRAIN_FRACTION)
    forward_negative = forward_negative_pool(config, history_rows, cache)
    return NegativeContext(
        history_rows=history_rows,
        records=records,
        split_periods=frozenset(row.period for row in records[split:]),
        negative_by_period=negative_by_period,
        forward_negative=forward_negative,
    )


def dbscan_negative_pool(
    row: stage61.Record,
    cache: stage72.stage71.stage69.OrganicCache,
) -> tuple[int, ...]:
    features = cache.features(index=cache.history_index(row.period), row=row)
    rank = stage72._rank_feature(row, features["dbscan_hot"], reverse=True)
    return stage72._negative_pool_from_rank(row, rank, size=NEGATIVE_SIZE, protected_prefix=PROTECTED_PREFIX)


def forward_negative_pool(
    config: Stage102Config,
    history_rows: Sequence[stage61.Draw],
    cache: stage72.stage71.stage69.OrganicCache,
) -> dict[str, Any]:
    live = json.loads(config.live_forecast_path.read_text(encoding="utf-8"))
    row = stage72.stage71._forward_record(live, history_rows)
    features = cache.features(index=len(history_rows), row=row)
    rank = stage72._rank_feature(row, features["dbscan_hot"], reverse=True)
    blocked = stage72._negative_pool_from_rank(row, rank, size=NEGATIVE_SIZE, protected_prefix=PROTECTED_PREFIX)
    return {"target_period": row.period, "negative_pool": list(blocked)}


def gated_rows(
    context: s101.StageContext,
    negative_by_period: Mapping[str, tuple[int, ...]],
) -> list[s101.PeriodPools]:
    rows = []
    for base in s101.period_pool_rows(context):
        if base.period not in negative_by_period:
            continue
        pair = s101.selected_actions(context, base.pos)
        pools = selected_baseline_pools(base.pools)
        pools.update(gated_pools_for_period(context, base.pos, pair, base.pools, negative_by_period[base.period]))
        rows.append(s101.PeriodPools(base.pos, base.period, base.actual, pools))
    return rows


def selected_baseline_pools(pools: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    return {name: pools[name] for name in BASELINE_POOLS}


def gated_pools_for_period(
    context: s101.StageContext,
    pos: int,
    pair: s101.ActionPair,
    base_pools: Mapping[str, tuple[int, ...]],
    negative: Sequence[int],
) -> dict[str, tuple[int, ...]]:
    requests = gate_requests()
    orders = {
        "yield": s101.fill_order(context, pos, (pair.yield_action,)),
        "jackpot": s101.fill_order(context, pos, (pair.jackpot_action,)),
        "dual": s101.fill_order(context, pos, (pair.yield_action, pair.jackpot_action)),
    }
    rows = {}
    for request in requests:
        for spec in GATE_SPECS:
            name = f"{request.base_name}_{spec}"
            rows[name] = gated_fill(base_pools[request.core_name], orders[request.action_family], request.target, negative, spec)
    return rows


def gate_requests() -> tuple[GateRequest, ...]:
    return (
        GateRequest("yield_fill15", "yield_ticket_pool", "yield", 15),
        GateRequest("jackpot_fill15", "jackpot_ticket_pool", "jackpot", 15),
        GateRequest("dual_fill15", "dual_ticket_union", "dual", 15),
        GateRequest("dual_fill20", "dual_ticket_union", "dual", 20),
    )


def gated_fill(
    core: Sequence[int],
    fill_order: Sequence[int],
    target: int,
    negative: Sequence[int],
    spec: str,
) -> tuple[int, ...]:
    if not core:
        return ()
    negative_set = set(int(number) for number in negative)
    start = list(s101.sorted_pool(core))
    if spec == "budget_refill2":
        start = remove_budgeted(start, negative, budget=2)
    elif spec == "budget_refill4":
        start = remove_budgeted(start, negative, budget=4)
    elif spec == "hard_refill6":
        start = [number for number in start if number not in negative_set]
    elif spec != "fill_exclude6":
        raise ValueError(f"unknown gate spec: {spec}")
    numbers = list(dict.fromkeys(int(number) for number in start))
    for number in fill_order:
        if len(numbers) >= target:
            break
        if number in negative_set or number in numbers:
            continue
        numbers.append(int(number))
    return tuple(sorted(numbers[:target]))


def remove_budgeted(start: Sequence[int], negative: Sequence[int], *, budget: int) -> list[int]:
    start_set = set(int(number) for number in start)
    remove = set(int(number) for number in negative if int(number) in start_set)
    selected = set(tuple(int(number) for number in negative if int(number) in remove)[:budget])
    return [int(number) for number in start if int(number) not in selected]


def payload_for(
    config: Stage102Config,
    context: s101.StageContext,
    negative: NegativeContext,
    rows: Sequence[s101.PeriodPools],
) -> dict[str, Any]:
    holdout_rows = [row for row in rows if row.period in negative.split_periods]
    full_metrics = metrics_for(rows)
    holdout_metrics = metrics_for(holdout_rows)
    return {
        "stage": "stage102_dbscan_reverse_pool_gate",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "dbscan_negative_space_may_help_as_final_reverse_pool_gate",
        "config": config_payload(config),
        "scope": scope_payload(context, negative, rows, holdout_rows),
        "negative_pool_audit": negative_pool_audit(rows, negative.negative_by_period, holdout_rows),
        "pool_metrics": {"full_overlap": full_metrics, "stage72_test_overlap": holdout_metrics},
        "top_deltas": {"full_overlap": top_deltas(full_metrics), "stage72_test_overlap": top_deltas(holdout_metrics)},
        "block_audit": block_audit(holdout_rows, selected_block_names(holdout_metrics)),
        "forward_pools": forward_pools(context, negative.forward_negative),
        "period_details": period_details(rows, selected_detail_names(holdout_metrics), negative.negative_by_period),
        "verdict": verdict(holdout_metrics),
    }


def config_payload(config: Stage102Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "predict_path": str(config.predict_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "output_dir": str(config.output_dir),
        "negative_key": f"dbscan_hot_exclude{NEGATIVE_SIZE}_p{PROTECTED_PREFIX}",
        "gate_specs": list(GATE_SPECS),
        "focus_bases": list(FOCUS_BASES),
    }


def scope_payload(
    context: s101.StageContext,
    negative: NegativeContext,
    rows: Sequence[s101.PeriodPools],
    holdout_rows: Sequence[s101.PeriodPools],
) -> dict[str, Any]:
    data = context.stage100.data
    periods = [row.period for row in rows]
    holdout = [row.period for row in holdout_rows]
    return {
        "stage101_eval_periods": len(context.stage100.eval_positions),
        "stage72_record_periods": len(negative.records),
        "overlap_periods": len(rows),
        "overlap_first_period": periods[0] if periods else None,
        "overlap_last_period": periods[-1] if periods else None,
        "stage72_test_overlap_periods": len(holdout_rows),
        "stage72_test_first_period": holdout[0] if holdout else None,
        "stage72_test_last_period": holdout[-1] if holdout else None,
        "last_settled_period": data.draws[data.period_indices[-1]].period,
    }


def negative_pool_audit(
    rows: Sequence[s101.PeriodPools],
    negative_by_period: Mapping[str, Sequence[int]],
    holdout_rows: Sequence[s101.PeriodPools],
) -> dict[str, Any]:
    return {
        "full_overlap": negative_summary(rows, negative_by_period),
        "stage72_test_overlap": negative_summary(holdout_rows, negative_by_period),
    }


def negative_summary(
    rows: Sequence[s101.PeriodPools],
    negative_by_period: Mapping[str, Sequence[int]],
) -> dict[str, Any]:
    hits = np.asarray([len(set(negative_by_period[row.period]) & row.actual) for row in rows], dtype=np.float64)
    expected = NEGATIVE_SIZE * s101.DRAW_SIZE / s101.NUMBER_UNIVERSE
    return {
        "periods": len(rows),
        "avg_hits": round(float(hits.mean()), 6) if len(hits) else 0.0,
        "random_expected_hits": round(expected, 6),
        "delta_vs_random": round(float(hits.mean() - expected), 6) if len(hits) else 0.0,
        "zero_hit_count": int(np.sum(hits == 0)) if len(hits) else 0,
        "one_or_less_count": int(np.sum(hits <= 1)) if len(hits) else 0,
        "max_hits": int(hits.max(initial=0.0)) if len(hits) else 0,
    }


def metrics_for(rows: Sequence[s101.PeriodPools]) -> dict[str, dict[str, Any]]:
    if not rows:
        return {}
    metrics = {}
    for name in s101.pool_names(rows):
        metric = s101.pool_metrics(name, rows)
        baseline = baseline_for(name)
        if baseline != name:
            metric.update(compare_to_baseline(rows, name, baseline))
        metrics[name] = metric
    return metrics


def baseline_for(name: str) -> str:
    for base in FOCUS_BASES:
        if name.startswith(f"{base}_"):
            return base
    return name


def compare_to_baseline(rows: Sequence[s101.PeriodPools], name: str, baseline: str) -> dict[str, Any]:
    samples = [(s101.sample_for(row, name), s101.sample_for(row, baseline)) for row in rows]
    active = [(left, right) for left, right in samples if left["size"] > 0]
    diffs = np.asarray([left["hits"] - right["hits"] for left, right in active], dtype=np.float64)
    ge5 = sum(left["hits"] >= 5 for left, _ in active) - sum(right["hits"] >= 5 for _, right in active)
    return {
        "baseline_pool": baseline,
        "avg_hit_delta_vs_baseline": round(float(diffs.mean()), 6) if len(diffs) else 0.0,
        "ge5_delta_vs_baseline": int(ge5),
        "paired_bootstrap": paired_bootstrap(diffs),
    }


def paired_bootstrap(diffs: np.ndarray) -> dict[str, Any]:
    if not len(diffs):
        return {"mean": 0.0, "ci95": [0.0, 0.0], "p_mean_le_zero": 1.0}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.choice(diffs, size=(BOOTSTRAP_REPS, len(diffs)), replace=True).mean(axis=1)
    return {
        "mean": round(float(diffs.mean()), 6),
        "ci95": [round(float(np.quantile(sample, 0.025)), 6), round(float(np.quantile(sample, 0.975)), 6)],
        "p_mean_le_zero": round(float(np.mean(sample <= 0.0)), 6),
    }


def top_deltas(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for name, row in metrics.items():
        if "baseline_pool" not in row:
            continue
        rows.append({
            "name": name,
            "baseline_pool": row["baseline_pool"],
            "avg_hit_delta_vs_baseline": row["avg_hit_delta_vs_baseline"],
            "hit_lift": row["hit_lift"],
            "ge5_delta_vs_baseline": row["ge5_delta_vs_baseline"],
            "avg_hits_active": row["avg_hits_active"],
            "active_periods": row["active_periods"],
            "bootstrap_ci95": row["paired_bootstrap"]["ci95"],
            "p_mean_le_zero": row["paired_bootstrap"]["p_mean_le_zero"],
        })
    return sorted(rows, key=lambda item: (-float(item["avg_hit_delta_vs_baseline"]), -float(item["hit_lift"]), item["name"]))


def selected_block_names(metrics: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    names = [row["name"] for row in top_deltas(metrics)[:3]]
    return tuple(dict.fromkeys(("yield_fill15", "dual_fill15", "dual_fill20", *names)))


def block_audit(rows: Sequence[s101.PeriodPools], names: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    return {name: block_rows(rows, name) for name in names if rows and name in rows[0].pools}


def block_rows(rows: Sequence[s101.PeriodPools], name: str) -> list[dict[str, Any]]:
    blocks = []
    for start in range(0, len(rows), BLOCK_SIZE):
        chunk = rows[start : start + BLOCK_SIZE]
        summary = s101.pool_metrics(name, chunk)
        blocks.append({**summary, "block": len(blocks) + 1, "first_period": chunk[0].period, "last_period": chunk[-1].period})
    return blocks


def forward_pools(context: s101.StageContext, forward_negative: Mapping[str, Any]) -> dict[str, Any]:
    pos = len(context.stage100.data.period_indices)
    pair = s101.selected_actions(context, pos)
    baseline = s101.pools_for_period(context, pos, pair)
    pools = selected_baseline_pools(baseline)
    negative = tuple(int(number) for number in forward_negative["negative_pool"])
    pools.update(gated_pools_for_period(context, pos, pair, baseline, negative))
    return {
        "target_period": forward_negative["target_period"],
        "negative_pool": list(negative),
        "pools": {name: {"size": len(pool), "numbers": list(pool)} for name, pool in pools.items()},
    }


def selected_detail_names(metrics: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    names = [row["name"] for row in top_deltas(metrics)[:5]]
    return tuple(dict.fromkeys((*BASELINE_POOLS, *names)))


def period_details(
    rows: Sequence[s101.PeriodPools],
    names: Sequence[str],
    negative_by_period: Mapping[str, Sequence[int]],
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        pools = {name: period_pool_detail(row, name) for name in names if name in row.pools}
        out.append({
            "period": row.period,
            "actual": sorted(row.actual),
            "dbscan_negative_pool": list(negative_by_period[row.period]),
            "pools": pools,
        })
    return out


def period_pool_detail(row: s101.PeriodPools, name: str) -> dict[str, Any]:
    pool = row.pools[name]
    hits = sorted(set(pool) & row.actual)
    return {"size": len(pool), "hits": len(hits), "hit_numbers": hits, "numbers": list(pool)}


def verdict(metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    ranked = top_deltas(metrics)
    best = ranked[0] if ranked else {}
    ci_low = float(best.get("bootstrap_ci95", [0.0, 0.0])[0]) if best else 0.0
    delta = float(best.get("avg_hit_delta_vs_baseline", 0.0)) if best else 0.0
    return {
        "production_allowed": False,
        "best_stage72_test_variant": best.get("name"),
        "best_delta_vs_baseline": round(delta, 6),
        "bootstrap_ci95_low": round(ci_low, 6),
        "dbscan_gate_helped_holdout": bool(delta > 0.0 and ci_low > 0.0),
        "recommendation": recommendation(delta, ci_low),
    }


def recommendation(delta: float, ci_low: float) -> str:
    if delta > 0.0 and ci_low > 0.0:
        return "dbscan gate has holdout coverage lift; keep shadow until a fresh forward window confirms it"
    if delta > 0.0:
        return "dbscan gate has weak positive mean but bootstrap crosses zero; do not promote"
    return "dbscan gate does not improve reverse-pool hit coverage on the holdout overlap"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage102_dbscan_reverse_pool_gate_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage102_dbscan_reverse_pool_gate_summary.md").write_text(markdown(payload), encoding="utf-8")
    write_period_csv(payload, output_dir / "stage102_period_details.csv")


def write_period_csv(payload: Mapping[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("period", "pool", "size", "hits", "actual", "dbscan_negative_pool", "hit_numbers", "numbers"),
        )
        writer.writeheader()
        for row in payload["period_details"]:
            for name, pool in row["pools"].items():
                writer.writerow({
                    "period": row["period"],
                    "pool": name,
                    "size": pool["size"],
                    "hits": pool["hits"],
                    "actual": fmt_csv_numbers(row["actual"]),
                    "dbscan_negative_pool": fmt_csv_numbers(row["dbscan_negative_pool"]),
                    "hit_numbers": fmt_csv_numbers(pool["hit_numbers"]),
                    "numbers": fmt_csv_numbers(pool["numbers"]),
                })


def fmt_csv_numbers(values: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=s101.s88.DEFAULT_HISTORY)
    parser.add_argument("--predict", type=Path, default=s101.s88.DEFAULT_PREDICT)
    parser.add_argument("--stage39-report", type=Path, default=DEFAULT_STAGE39)
    parser.add_argument("--live-forecast", type=Path, default=DEFAULT_LIVE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=s101.s88.EVAL_PERIODS)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage102Config:
    return Stage102Config(
        history_path=args.history,
        predict_path=args.predict,
        stage39_report_path=args.stage39_report,
        live_forecast_path=args.live_forecast,
        output_dir=args.output_dir,
        eval_periods=int(args.eval_periods),
    )


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
