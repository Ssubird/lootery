"""Stage60 - big pool first, negative pool second, then downstream flow.

This shadow experiment keeps production untouched.  It tests whether the
"large candidate pool -> negative-space pruning -> portfolio/wheeling" idea
survives the same historical Stage39 validation surface used by recent model
work.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.negative_pool_core.common import (
    BASE_STAKE,
    BIG_POOL_SIZE,
    MAX_PAIRWISE_JACCARD,
    NUMBER_UNIVERSE,
    PORTFOLIO_SIZES,
    TRAIN_FRACTION,
    BuyStrategy,
    Plan,
    PlanVariant,
    Record,
    Stage60Config,
    SupportState,
    bet_summary as _bet_summary,
    buy_strategies as _buy_strategies,
    chunk_tickets as _chunk_tickets,
    delta as _delta,
    entry_weight as _entry_weight,
    hit_summary as _hit_summary,
    jaccard as _jaccard,
    mean_value as _mean,
    negative_plan as _negative_plan,
    plan_variants as _plan_variants,
    pool_hits as _pool_hits,
    support_state as _support_state,
    ticket_eval as _ticket_eval,
    ticket_support as _ticket_support,
    ticket_tuple as _ticket_tuple,
    top_rows as _top_rows,
)


def run(config: Stage60Config) -> dict[str, Any]:
    history = _load_history(config.history_path)
    records = _load_records(config.stage39_report_path, history)
    variants = _plan_variants()
    strategies = _buy_strategies()
    payload = {
        "stage": "stage60_big_negative_architecture",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hypothesis": "large_pool_first_then_negative_space_pruning_then_architecture_flow",
        "config": {
            "history_path": str(config.history_path),
            "stage39_report_path": str(config.stage39_report_path),
            "live_forecast_path": str(config.live_forecast_path),
            "train_fraction": TRAIN_FRACTION,
            "big_pool_size": BIG_POOL_SIZE,
            "max_pairwise_jaccard": MAX_PAIRWISE_JACCARD,
        },
        "period_count": len(records),
        "first_period": records[0].period if records else None,
        "last_period": records[-1].period if records else None,
        "pool_layer": _pool_layer(records, variants),
        "portfolio_layer": _portfolio_layer(records, variants),
        "buy_layer": _buy_layer(records, variants, strategies),
        "forward": _forward(config.live_forecast_path, variants, strategies),
    }
    payload["verdict"] = _verdict(payload)
    _write(payload, config.output_dir)
    return payload


def _load_history(path: Path) -> dict[str, frozenset[int]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(row["period"]): frozenset(int(number) for number in row["numbers"])
        for row in rows
        if row.get("period") and row.get("numbers")
    }


def _load_records(path: Path, history: Mapping[str, frozenset[int]]) -> list[Record]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[Record] = []
    for decision in payload.get("decisions") or []:
        period = str(decision.get("period"))
        actual = history.get(period)
        top_k = tuple(decision.get("top_k") or [])
        if not actual or not top_k:
            continue
        rows.append(Record(period=period, actual=actual, top_k=top_k, state=_support_state(top_k)))
    rows.sort(key=lambda row: int(row.period))
    return rows


def _pool_layer(records: Sequence[Record], variants: Sequence[PlanVariant]) -> dict[str, Any]:
    rows: dict[str, dict[str, list[int]]] = {variant.name: {"20": [], "30": [], "40": []} for variant in variants}
    for record in records:
        for variant in variants:
            plan = variant.build(record.state)
            for size in (20, 30, 40):
                rows[variant.name][str(size)].append(_pool_hits(plan.ranking[:size], record.actual))
    full = {name: {size: _hit_summary(hits) for size, hits in by_size.items()} for name, by_size in rows.items()}
    split = _pool_split(rows)
    return {"full": full, "split_validation": split, "delta_vs_baseline": _pool_deltas(rows)}


def _pool_split(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    split_index = int(len(next(iter(next(iter(rows.values())).values()))) * TRAIN_FRACTION)
    out: dict[str, Any] = {"train_periods": split_index, "by_pool_size": {}}
    for size in ("20", "30", "40"):
        best = max(rows, key=lambda name: _mean(rows[name][size][:split_index]))
        baseline_hits = rows["baseline_positive"][size][split_index:]
        selected_hits = rows[best][size][split_index:]
        out["by_pool_size"][size] = {
            "selected": best,
            "train": _hit_summary(rows[best][size][:split_index]),
            "test": _hit_summary(selected_hits),
            "baseline_test": _hit_summary(baseline_hits),
            "test_delta_vs_baseline": _delta(selected_hits, baseline_hits),
        }
    return out


def _pool_deltas(rows: Mapping[str, Mapping[str, Sequence[int]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, by_size in rows.items():
        if name == "baseline_positive":
            continue
        out[name] = {
            size: _delta(hits, rows["baseline_positive"][size])
            for size, hits in by_size.items()
        }
    return out


def _portfolio_layer(records: Sequence[Record], variants: Sequence[PlanVariant]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for variant in variants:
        by_size: dict[str, list[dict[str, Any]]] = {str(size): [] for size in PORTFOLIO_SIZES}
        for record in records:
            plan = variant.build(record.state)
            candidates = _candidate_tickets(record=record, plan=plan)
            for size in PORTFOLIO_SIZES:
                tickets = [row["ticket"] for row in _select_portfolio(candidates, max_tickets=size)]
                by_size[str(size)].append(_ticket_eval(tickets=tickets, actual=record.actual, play="xuan5"))
        out[variant.name] = {size: _bet_summary(rows) for size, rows in by_size.items()}
    return {"full": out, "delta_vs_baseline": _portfolio_deltas(out)}


def _candidate_tickets(*, record: Record, plan: Plan) -> list[dict[str, Any]]:
    candidates: dict[tuple[int, ...], dict[str, Any]] = {}
    allowed = set(plan.big_pool)
    negative = set(plan.negative_pool)
    for index, entry in enumerate(record.top_k):
        ticket = _ticket_tuple(entry.get("ticket") or [])
        if len(ticket) == 5 and set(ticket) <= allowed and not set(ticket) & negative:
            score = _entry_weight(entry, index=index, total=len(record.top_k)) + _ticket_support(ticket, record.state)
            _upsert_candidate(candidates, ticket=ticket, score=score, source="original_top_k")
    for ticket, source in _synthetic_tickets(plan.ranking, plan.big_pool):
        _upsert_candidate(candidates, ticket=ticket, score=_ticket_support(ticket, record.state), source=source)
    return sorted(candidates.values(), key=lambda row: (-float(row["score"]), row["ticket"]))


def _synthetic_tickets(ranking: Sequence[int], big_pool: Sequence[int]) -> list[tuple[tuple[int, ...], str]]:
    rows: list[tuple[tuple[int, ...], str]] = []
    for start in range(0, 16):
        rows.append((_ticket_tuple(ranking[start : start + 5]), "rank_window"))
    for offset in range(5):
        rows.append((_ticket_tuple(ranking[offset:25:5]), "rank_stride"))
    rows.extend((ticket, "big_pool_chunk") for ticket in _chunk_tickets(big_pool, width=5, chunks=8))
    return [(ticket, source) for ticket, source in rows if len(ticket) == 5]


def _upsert_candidate(
    candidates: dict[tuple[int, ...], dict[str, Any]],
    *,
    ticket: tuple[int, ...],
    score: float,
    source: str,
) -> None:
    old = candidates.get(ticket)
    if old is None or float(score) > float(old["score"]):
        candidates[ticket] = {"ticket": list(ticket), "score": round(float(score), 8), "source_layer": source}


def _select_portfolio(candidates: Sequence[Mapping[str, Any]], *, max_tickets: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        ticket = [int(number) for number in candidate["ticket"]]
        if any(_jaccard(ticket, chosen["ticket"]) > MAX_PAIRWISE_JACCARD for chosen in selected):
            continue
        selected.append({"ticket": ticket, "score": candidate["score"], "source_layer": candidate["source_layer"]})
        if len(selected) >= max_tickets:
            break
    return selected


def _buy_layer(
    records: Sequence[Record],
    variants: Sequence[PlanVariant],
    strategies: Sequence[BuyStrategy],
) -> dict[str, Any]:
    rows: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        for strategy in strategies:
            key = f"{variant.name}::{strategy.name}"
            rows[key] = []
            for record in records:
                plan = variant.build(record.state)
                tickets = strategy.build(plan)
                rows[key].append(_ticket_eval(tickets=tickets, actual=record.actual, play=strategy.play))
    return {
        "full": {key: _bet_summary(value) for key, value in rows.items()},
        "split_validation": _buy_split(rows),
        "top_by_roi": _top_rows(rows, metric="roi"),
        "top_by_hit4plus": _top_rows(rows, metric="hit4plus_rate"),
    }


def _buy_split(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    split_index = int(len(next(iter(rows.values()))) * TRAIN_FRACTION)
    scored = []
    for key, value in rows.items():
        train = _bet_summary(value[:split_index])
        test = _bet_summary(value[split_index:])
        scored.append({"key": key, "train": train, "test": test})
    scored.sort(key=lambda row: (-float(row["train"]["roi"]), -float(row["train"]["hit4plus_rate"]), row["key"]))
    return {"train_periods": split_index, "test_periods": len(next(iter(rows.values()))) - split_index, "top_train": scored[:20]}


def _portfolio_deltas(out: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    baseline = out["baseline_positive"]
    for name, by_size in out.items():
        if name == "baseline_positive":
            continue
        result[name] = {
            size: {
                "roi_delta": round(float(row["roi"]) - float(baseline[size]["roi"]), 6),
                "hit4plus_delta": int(row["hit4plus_count"]) - int(baseline[size]["hit4plus_count"]),
                "avg_best_hits_delta": round(float(row["avg_best_hits"]) - float(baseline[size]["avg_best_hits"]), 6),
            }
            for size, row in by_size.items()
        }
    return result


def _forward(path: Path, variants: Sequence[PlanVariant], strategies: Sequence[BuyStrategy]) -> dict[str, Any]:
    live = json.loads(path.read_text(encoding="utf-8"))
    state = _support_state(live.get("top_k") or [])
    selected = {variant.name: variant.build(state) for variant in variants}
    return {
        "target_period": str(live.get("period")),
        "plans": {name: _forward_plan(plan=plan, strategies=strategies) for name, plan in selected.items()},
    }


def _forward_plan(*, plan: Plan, strategies: Sequence[BuyStrategy]) -> dict[str, Any]:
    return {
        "family": plan.family,
        "big_pool40": list(plan.big_pool),
        "negative_pool": list(plan.negative_pool),
        "ranking_top20": list(plan.ranking[:20]),
        "purchase_examples": [_purchase_payload(strategy=strategy, plan=plan) for strategy in strategies],
    }


def _purchase_payload(*, strategy: BuyStrategy, plan: Plan) -> dict[str, Any]:
    tickets = strategy.build(plan)
    payload = {
        "name": strategy.name,
        "play": strategy.play,
        "form": strategy.form,
        "ticket_count": len(tickets),
        "stake": float(BASE_STAKE * len(tickets)),
    }
    if strategy.form == "fushi":
        payload["pool"] = list(_fushi_pool_for(strategy=strategy, plan=plan))
    elif strategy.form == "dantuo":
        payload["dan"] = list(plan.ranking[:2])
        payload["tuo"] = list(plan.ranking[2:10])
    elif len(tickets) <= 80:
        payload["tickets"] = [list(ticket) for ticket in tickets]
    return payload


def _fushi_pool_for(*, strategy: BuyStrategy, plan: Plan) -> tuple[int, ...]:
    if strategy.name == "xuan5_fushi_top10":
        return plan.ranking[:10]
    if strategy.name == "xuan6_fushi_top8":
        return plan.ranking[:8]
    if strategy.name == "xuan7_fushi_top10":
        return plan.ranking[:10]
    return ()


def _verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    pool40 = payload["pool_layer"]["split_validation"]["by_pool_size"]["40"]
    buy_top = payload["buy_layer"]["split_validation"]["top_train"][:5]
    promoted = pool40["selected"] != "baseline_positive" and pool40["test_delta_vs_baseline"]["mean_diff"] > 0
    return {
        "production_allowed": False,
        "pool40_shadow_candidate": bool(promoted),
        "pool40_selected": pool40["selected"],
        "pool40_test_delta": pool40["test_delta_vs_baseline"]["mean_diff"],
        "buy_layer_note": "buy strategies are diagnostic; promote only after separate rolling/live validation",
        "top_train_buy_keys": [row["key"] for row in buy_top],
    }


def _write(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage60_big_negative_architecture_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage60_big_negative_architecture_summary.md").write_text(_markdown(payload), encoding="utf-8")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage60 - Big Pool Then Negative Pool", "", f"- generated_at: `{payload['generated_at']}`"]
    lines += [f"- periods: `{payload['period_count']}` ({payload['first_period']} - {payload['last_period']})", ""]
    lines += ["## Pool Split", "", "| pool | selected | test avg | baseline avg | delta |", "|---|---|---:|---:|---:|"]
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        lines.append(
            f"| {size} | {row['selected']} | {row['test']['avg_hits']:.3f} | "
            f"{row['baseline_test']['avg_hits']:.3f} | {row['test_delta_vs_baseline']['mean_diff']:+.3f} |"
        )
    lines += ["", "## Portfolio Delta Vs Baseline", ""]
    for name, by_size in payload["portfolio_layer"]["delta_vs_baseline"].items():
        for size, row in by_size.items():
            lines.append(f"- `{name}` portfolio{size}: ROI {row['roi_delta']:+.3f}, hit4+ {row['hit4plus_delta']:+d}")
    lines += ["", "## Buy Layer Top Train-Selected", ""]
    for row in payload["buy_layer"]["split_validation"]["top_train"][:10]:
        test = row["test"]
        lines.append(
            f"- `{row['key']}` test ROI `{test['roi']:.3f}`, hit4+ `{test['hit4plus_count']}`, "
            f"avg best `{test['avg_best_hits']:.3f}`"
        )
    forward = payload["forward"]
    lines += ["", "## Forward Pools", "", f"- target_period: `{forward['target_period']}`"]
    for name, plan in forward["plans"].items():
        lines.append(f"- `{name}` neg `{_fmt(plan['negative_pool'])}` big40 `{_fmt(plan['big_pool40'])}`")
    return "\n".join(lines).rstrip() + "\n"


def _fmt(numbers: Sequence[int]) -> str:
    return " ".join(f"{int(number):02d}" for number in numbers)


def _parse_args(argv: Sequence[str] | None = None) -> Stage60Config:
    parser = argparse.ArgumentParser(description="Stage60 big negative architecture experiment")
    parser.add_argument("--history", type=Path, default=ROOT / "data" / "raw" / "keno8_history.json")
    parser.add_argument(
        "--stage39-report",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v83_stage39_topk30_20260521" / "stage39_report.json",
    )
    parser.add_argument(
        "--live-forecast",
        type=Path,
        default=ROOT / "reports" / "daily_keno8" / "keno8_live_forecast.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "experiments" / "v94_stage60_big_negative_architecture_20260526",
    )
    args = parser.parse_args(argv)
    return Stage60Config(
        history_path=args.history,
        stage39_report_path=args.stage39_report,
        live_forecast_path=args.live_forecast,
        output_dir=args.output_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(_parse_args(argv))
    print("[stage60] pool split:")
    for size, row in payload["pool_layer"]["split_validation"]["by_pool_size"].items():
        print(f"  pool{size}: {row['selected']} delta={row['test_delta_vs_baseline']['mean_diff']:+.3f}")
    print("[stage60] top buy test rows:")
    for row in payload["buy_layer"]["split_validation"]["top_train"][:5]:
        print(f"  {row['key']}: test_roi={row['test']['roi']:+.3f} hit4+={row['test']['hit4plus_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
