"""Stage75 - optimize swap budgets and consensus candidate insertion."""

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
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.negative_pool_core.common import Plan, complete_ranking, hit_summary, pool_hits
from co_data_mingpan.negative_pool_core import records as stage61
from experiments.stage73_positive_rerank_optimizer import run as stage73
from experiments.stage74_diff_number_attribution import run as stage74

POOL_SIZES = (12, 20, 30, 40)
INSERT_COUNTS = (4, 6, 8, 10, 12, 16, 20, 24)
METHODS = ("pair", "organic", "blend", "pairwise", "consensus", "conservative")
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v109_stage75_swap_budget_optimizer_20260527"


@dataclass(frozen=True)
class Stage75Config:
    history_path: Path
    stage39_report_path: Path
    live_forecast_path: Path
    output_dir: Path


def run(config: Stage75Config) -> dict[str, Any]:
    history_rows = stage61._load_history_rows(config.history_path)
    records = stage61._load_records(config.stage39_report_path, history_rows)
    split = int(len(records) * stage73.TRAIN_FRACTION)
    cache = stage73.stage69.OrganicCache(history_rows, {row.period: index for index, row in enumerate(history_rows)})
    bundle = stage73._train_rankers(records[:split], cache)
    plans = _plan_matrix(records, cache, bundle)
    pool_layer = _pool_layer(records, plans, split)
    payload = {
        "stage": "stage75_swap_budget_optimizer",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "diff_attribution_can_be_improved_by_tuning_swap_budget_and_requiring_source_consensus",
        "config": _config_payload(config),
        "period_count": len(records),
        "train_periods": split,
        "test_periods": len(records) - split,
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "pool_layer": pool_layer,
        "diff_layer": _diff_layer(records[split:], _slice_plans(plans, split)),
        "forward": _forward(config.live_forecast_path, history_rows, cache, bundle, pool_layer),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _config_payload(config: Stage75Config) -> dict[str, Any]:
    return {
        "history_path": str(config.history_path),
        "stage39_report_path": str(config.stage39_report_path),
        "live_forecast_path": str(config.live_forecast_path),
        "negative_gate": f"dbscan_hot_exclude{stage73.NEGATIVE_SIZE}_p{stage73.PROTECTED_PREFIX}",
        "insert_counts": list(INSERT_COUNTS),
        "methods": list(METHODS),
    }


def _plan_matrix(
    records: Sequence[stage61.Record],
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
) -> dict[str, list[Plan]]:
    rows = {"baseline_main": [], "kill_main": []}
    for method in METHODS:
        for count in INSERT_COUNTS:
            rows[f"{method}_insert{count}"] = []
    for row in records:
        blocked = stage73._negative_pool(row, cache)
        rows["baseline_main"].append(_plan("baseline_main", row.state.positive, ()))
        rows["kill_main"].append(_plan("kill_main", _remove_then_append(row.state.positive, blocked), blocked))
        for method in METHODS:
            candidates = _candidates(method, row, cache, bundle)
            for count in INSERT_COUNTS:
                ranking = _insert_after10(row, candidates, blocked, insert_count=count)
                rows[f"{method}_insert{count}"].append(_plan(f"{method}_insert{count}", ranking, blocked))
    return rows


def _plan(name: str, ranking: Sequence[int], blocked: Sequence[int]) -> Plan:
    full = complete_ranking(tuple(ranking))
    return Plan(name=name, family="stage75_swap_budget", ranking=full, big_pool=full[:40], negative_pool=tuple(blocked))


def _remove_then_append(ranking: Sequence[int], blocked: Sequence[int]) -> tuple[int, ...]:
    blocked_set = set(blocked)
    return complete_ranking(tuple(number for number in ranking if number not in blocked_set) + tuple(blocked))


def _candidates(
    method: str,
    row: stage61.Record,
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
) -> tuple[int, ...]:
    if method == "pair":
        return stage73._positive_candidates(row, cache, "pair")
    if method == "organic":
        return stage73._positive_candidates(row, cache, "organic_purchase")
    if method == "blend":
        return stage73._blend_candidates(row, cache)
    if method == "pairwise":
        return stage73._model_candidates(row, cache, bundle.pairwise, "pairwise")
    if method == "consensus":
        return _consensus_candidates(row, cache, bundle)
    if method == "conservative":
        return _conservative_candidates(row, cache, bundle)
    raise ValueError(f"unknown method: {method}")


def _consensus_candidates(
    row: stage61.Record,
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
) -> tuple[int, ...]:
    ranks = _rank_maps(row, cache, bundle)
    return tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: _consensus_key(number, row, ranks)))


def _conservative_candidates(
    row: stage61.Record,
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
) -> tuple[int, ...]:
    ranks = _rank_maps(row, cache, bundle)
    primary = [
        number for number in stage61.NUMBER_UNIVERSE
        if ranks["pair"][number] <= 32 and ranks["organic"][number] <= 32
    ]
    primary.sort(key=lambda number: (ranks["pair"][number] + ranks["organic"][number], ranks["pairwise"][number], number))
    filler = [number for number in _consensus_candidates(row, cache, bundle) if number not in set(primary)]
    return tuple(primary + filler)


def _rank_maps(
    row: stage61.Record,
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
) -> dict[str, dict[int, int]]:
    rankings = {
        "pair": stage73._positive_candidates(row, cache, "pair"),
        "organic": stage73._positive_candidates(row, cache, "organic_purchase"),
        "blend": stage73._blend_candidates(row, cache),
        "pairwise": stage73._model_candidates(row, cache, bundle.pairwise, "pairwise"),
    }
    return {name: _rank_map(ranking) for name, ranking in rankings.items()}


def _rank_map(ranking: Sequence[int]) -> dict[int, int]:
    positions = {number: index + 1 for index, number in enumerate(ranking)}
    return {number: positions.get(number, 81) for number in stage61.NUMBER_UNIVERSE}


def _consensus_key(number: int, row: stage61.Record, ranks: Mapping[str, Mapping[int, int]]) -> tuple[float, float, int]:
    top24_votes = sum(rank[number] <= 24 for rank in ranks.values())
    top40_votes = sum(rank[number] <= 40 for rank in ranks.values())
    rank_sum = sum(rank[number] for rank in ranks.values())
    score = 3.0 * top24_votes + top40_votes - rank_sum / 80.0
    return (-score, -float(row.state.support[number]), number)


def _insert_after10(
    row: stage61.Record,
    candidates: Sequence[int],
    blocked: Sequence[int],
    *,
    insert_count: int,
) -> tuple[int, ...]:
    blocked_set = set(blocked)
    prefix = tuple(number for number in row.state.positive[:stage73.PROTECTED_PREFIX] if number not in blocked_set)
    added = tuple(number for number in candidates if number not in set(prefix) and number not in blocked_set)[:insert_count]
    tail = tuple(number for number in row.state.positive[stage73.PROTECTED_PREFIX:] if number not in set(added) and number not in blocked_set)
    return complete_ranking(prefix + added + tail + tuple(blocked))


def _pool_layer(
    records: Sequence[stage61.Record],
    plans: Mapping[str, Sequence[Plan]],
    split: int,
) -> dict[str, Any]:
    rows = {}
    baseline = plans["baseline_main"]
    for name, plan_rows in plans.items():
        rows[name] = {}
        for size in POOL_SIZES:
            hits = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, plan_rows)]
            base = [pool_hits(plan.ranking[:size], row.actual) for row, plan in zip(records, baseline)]
            rows[name][str(size)] = _metric_row(hits, base, split)
    return {"by_plan": rows, "top_test_deltas": _top_test_deltas(rows), "selected_by_train": _selected_by_train(rows)}


def _metric_row(hits: Sequence[int], baseline: Sequence[int], split: int) -> dict[str, Any]:
    return {
        "train": hit_summary(hits[:split]),
        "test": hit_summary(hits[split:]),
        "baseline_train": hit_summary(baseline[:split]),
        "baseline_test": hit_summary(baseline[split:]),
        "train_delta": stage61._delta(hits[:split], baseline[:split]),
        "test_delta": stage61._delta(hits[split:], baseline[split:]),
    }


def _top_test_deltas(rows: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> list[dict[str, Any]]:
    out = []
    for name, by_size in rows.items():
        for size, row in by_size.items():
            out.append(_delta_row(name, size, row, "test"))
    return sorted(out, key=lambda row: (-row["delta"], row["key"]))


def _selected_by_train(rows: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    selected = {}
    for size in tuple(str(value) for value in POOL_SIZES):
        name = max(rows, key=lambda plan: float(rows[plan][size]["train_delta"]["mean_diff"]))
        selected[size] = _delta_row(name, size, rows[name][size], "test")
        selected[size]["selected_by_train_delta"] = float(rows[name][size]["train_delta"]["mean_diff"])
    return selected


def _delta_row(name: str, size: str, row: Mapping[str, Any], split_name: str) -> dict[str, Any]:
    return {
        "key": f"{name}::pool{size}",
        "plan": name,
        "pool_size": int(size),
        "delta": float(row[f"{split_name}_delta"]["mean_diff"]),
        "avg_hits": float(row[split_name]["avg_hits"]),
        "baseline_avg": float(row[f"baseline_{split_name}"]["avg_hits"]),
    }


def _slice_plans(plans: Mapping[str, Sequence[Plan]], split: int) -> dict[str, Sequence[Plan]]:
    return {name: tuple(plan_rows[split:]) for name, plan_rows in plans.items()}


def _diff_layer(records: Sequence[stage61.Record], plans: Mapping[str, Sequence[Plan]]) -> dict[str, Any]:
    baseline = plans["baseline_main"]
    rows = []
    for name, plan_rows in plans.items():
        if name == "baseline_main":
            continue
        for size in POOL_SIZES:
            rows.append(stage74._plan_pool_attribution(records, baseline, plan_rows, name, size))
    return {"top_positive_net": sorted(rows, key=lambda row: (-float(row["avg_net_hits"]), row["key"]))[:16]}


def _forward(
    live_path: Path,
    history_rows: Sequence[stage61.Draw],
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
    pool_layer: Mapping[str, Any],
) -> dict[str, Any]:
    live = json.loads(live_path.read_text(encoding="utf-8"))
    row = stage73.stage71._forward_record(live, history_rows)
    selected = _forward_plan_names(pool_layer)
    index = len(history_rows)
    return {
        "target_period": row.period,
        "negative_pool": list(stage73._negative_pool(row, cache, index_override=index)),
        "plans": {name: list(_forward_ranking(name, row, cache, bundle, index)[:20]) for name in selected},
    }


def _forward_plan_names(pool_layer: Mapping[str, Any]) -> tuple[str, ...]:
    selected = {row["plan"] for row in pool_layer["selected_by_train"].values()}
    selected.update(row["plan"] for row in pool_layer["top_test_deltas"][:4])
    return tuple(sorted(selected))


def _forward_ranking(
    name: str,
    row: stage61.Record,
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
    index: int,
) -> tuple[int, ...]:
    blocked = stage73._negative_pool(row, cache, index_override=index)
    if name == "baseline_main":
        return complete_ranking(row.state.positive)
    if name == "kill_main":
        return _remove_then_append(row.state.positive, blocked)
    method, count = _parse_plan_name(name)
    candidates = _forward_candidates(method, row, cache, bundle, index)
    return _insert_after10(row, candidates, blocked, insert_count=count)


def _parse_plan_name(name: str) -> tuple[str, int]:
    method, raw_count = name.split("_insert", 1)
    return method, int(raw_count)


def _forward_candidates(
    method: str,
    row: stage61.Record,
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
    index: int,
) -> tuple[int, ...]:
    if method == "pair":
        return stage73._positive_candidates(row, cache, "pair", index_override=index)
    if method == "organic":
        return stage73._positive_candidates(row, cache, "organic_purchase", index_override=index)
    if method == "blend":
        return stage73._blend_candidates(row, cache, index_override=index)
    if method == "pairwise":
        return stage73._model_candidates(row, cache, bundle.pairwise, "pairwise", index_override=index)
    return _forward_consensus(method, row, cache, bundle, index)


def _forward_consensus(
    method: str,
    row: stage61.Record,
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
    index: int,
) -> tuple[int, ...]:
    ranks = _forward_rank_maps(row, cache, bundle, index)
    if method == "consensus":
        return tuple(sorted(stage61.NUMBER_UNIVERSE, key=lambda number: _consensus_key(number, row, ranks)))
    primary = [number for number in stage61.NUMBER_UNIVERSE if ranks["pair"][number] <= 32 and ranks["organic"][number] <= 32]
    primary.sort(key=lambda number: (ranks["pair"][number] + ranks["organic"][number], ranks["pairwise"][number], number))
    filler = [number for number in _forward_consensus("consensus", row, cache, bundle, index) if number not in set(primary)]
    return tuple(primary + filler)


def _forward_rank_maps(
    row: stage61.Record,
    cache: stage73.stage69.OrganicCache,
    bundle: stage73.RankerBundle,
    index: int,
) -> dict[str, dict[int, int]]:
    rankings = {
        "pair": stage73._positive_candidates(row, cache, "pair", index_override=index),
        "organic": stage73._positive_candidates(row, cache, "organic_purchase", index_override=index),
        "blend": stage73._blend_candidates(row, cache, index_override=index),
        "pairwise": stage73._model_candidates(row, cache, bundle.pairwise, "pairwise", index_override=index),
    }
    return {name: _rank_map(ranking) for name, ranking in rankings.items()}


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    top = payload["pool_layer"]["top_test_deltas"][0]
    return {
        "production_allowed": False,
        "best_test_key": top["key"],
        "best_test_delta": top["delta"],
        "selected_by_train": payload["pool_layer"]["selected_by_train"],
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage75_swap_budget_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage75_swap_budget_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage75 - Swap Budget Optimizer",
        "",
        f"- generated_at: `{payload['generated_at']}`",
        f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})",
        f"- train/test: `{payload['train_periods']}` / `{payload['test_periods']}`",
        "",
        "## Top Test Deltas",
        "",
    ]
    for row in payload["pool_layer"]["top_test_deltas"][:16]:
        lines.append(f"- `{row['key']}` delta `{row['delta']:+.3f}`, test `{row['avg_hits']:.3f}` vs `{row['baseline_avg']:.3f}`")
    lines.extend(["", "## Selected By Train", ""])
    for size, row in payload["pool_layer"]["selected_by_train"].items():
        lines.append(f"- pool{size}: `{row['key']}` train_delta `{row['selected_by_train_delta']:+.3f}`, test_delta `{row['delta']:+.3f}`")
    lines.extend(["", "## Diff Net", ""])
    for row in payload["diff_layer"]["top_positive_net"][:10]:
        lines.append(
            f"- `{row['key']}` changed `{row['avg_changed_count']:.3f}`, "
            f"net `{row['avg_net_hits']:+.3f}`, added_rate `{row['added_hit_rate']:.3f}`, removed_rate `{row['removed_hit_rate']:.3f}`"
        )
    lines.extend(["", "## Forward", "", f"- target_period: `{payload['forward']['target_period']}`"])
    lines.append(f"- negative_pool: `{_fmt(payload['forward']['negative_pool'])}`")
    for name, ranking in payload["forward"]["plans"].items():
        lines.append(f"- `{name}`: `{_fmt(ranking)}`")
    return "\n".join(lines) + "\n"


def _fmt(values: Sequence[int]) -> str:
    return " ".join(f"{int(value):02d}" for value in values) if values else "-"


def _parse_args(argv: Sequence[str] | None = None) -> Stage75Config:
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
    return Stage75Config(args.history, args.stage39_report, args.live_forecast, args.output_dir)


if __name__ == "__main__":
    result = run(_parse_args())
    print("[stage75] top test deltas:")
    for row in result["pool_layer"]["top_test_deltas"][:8]:
        print(f"  {row['key']}: delta={row['delta']:+.3f}")
