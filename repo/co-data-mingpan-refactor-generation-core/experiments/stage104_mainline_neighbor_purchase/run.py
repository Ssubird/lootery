"""Stage104 - mainline neighbor purchase audit.

Tests whether the common "near miss" feeling around mainline numbers can be
converted into profitable purchase strategies.  The experiment is shadow-only:
it audits exact top5 tickets, +/-1 shifted tickets, one/two-neighbor swaps, and
small halo wheels on the current mainline ranking sources.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
import json
import sys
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

from co_data_mingpan.config import load_config
from co_data_mingpan.constants import BASE_STAKE, KENO8_MAX_NUMBER, KENO8_MIN_NUMBER
from co_data_mingpan.evaluation.roi import evaluate_tickets, prize_for_hits
from co_data_mingpan.fusion.source_set import build_runtime_source_set
from co_data_mingpan.sources.models import NumberSource
from experiments.stage104_mainline_neighbor_purchase.reporting import markdown


DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v138_stage104_mainline_neighbor_purchase_20260601"
SOURCE_NAMES = (
    "mingpan_line",
    "data_line",
    "fusion_line",
    "residual_attention_reference",
    "residual_attention_line",
    "rrf_main_four",
    "rrf_fusion_residual_ml",
)
FUSED_SPECS = {
    "rrf_main_four": ("mingpan_line", "data_line", "fusion_line", "residual_attention_reference"),
    "rrf_fusion_residual_ml": ("fusion_line", "residual_attention_line"),
}
DETAIL_MODELS = ("fusion_line", "residual_attention_line", "rrf_fusion_residual_ml")


@dataclass(frozen=True)
class Stage104Config:
    config_path: Path = ROOT / "config" / "keno8.yaml"
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = 240
    extra_actual_period: str | None = None
    extra_actual_numbers: tuple[int, ...] = ()
    manual_pool: tuple[int, ...] = ()


@dataclass(frozen=True)
class Event:
    period: str
    model: str
    ranked: tuple[int, ...]
    actual: frozenset[int]


@dataclass(frozen=True)
class Strategy:
    name: str
    label: str


def run(config: Stage104Config) -> dict[str, Any]:
    app_config = load_config(config.config_path)
    source_set = build_runtime_source_set(app_config)
    historical = build_event_panel(source_set.historical)
    current = build_current_panel(source_set.current, config)
    strategies = strategy_specs()
    metrics = evaluate_panel(historical, strategies, config.eval_periods)
    diagnostics = near_miss_diagnostics(historical, config.eval_periods)
    forward = forward_panel(current, strategies, config)
    payload = payload_for(config, historical, metrics, diagnostics, forward)
    write_outputs(payload, config.output_dir)
    return payload


def build_event_panel(sources: Sequence[NumberSource]) -> dict[str, tuple[Event, ...]]:
    by_name = source_events(sources)
    for fused_name, members in FUSED_SPECS.items():
        by_name[fused_name] = fused_events(by_name, fused_name, members)
    return {name: tuple(rows) for name, rows in by_name.items() if name in SOURCE_NAMES}


def source_events(sources: Sequence[NumberSource]) -> dict[str, tuple[Event, ...]]:
    rows: dict[str, list[Event]] = defaultdict(list)
    for source in sources:
        if source.name not in SOURCE_NAMES or not source.actual_numbers:
            continue
        rows[source.name].append(
            Event(source.period, source.name, tuple(source.ranked_numbers), source.actual_numbers)
        )
    return {name: tuple(sorted(values, key=lambda row: int(row.period))) for name, values in rows.items()}


def fused_events(
    by_name: Mapping[str, Sequence[Event]],
    model: str,
    members: Sequence[str],
) -> tuple[Event, ...]:
    lookups = {name: {event.period: event for event in by_name.get(name, ())} for name in members}
    periods = sorted(set.intersection(*(set(item) for item in lookups.values())), key=int)
    rows = []
    for period in periods:
        events = [lookups[name][period] for name in members]
        actuals = {event.actual for event in events}
        if len(actuals) != 1:
            raise ValueError(f"actual mismatch for fused model {model} at {period}")
        rows.append(Event(period, model, rrf_rank([event.ranked for event in events]), next(iter(actuals))))
    return tuple(rows)


def rrf_rank(rankings: Sequence[Sequence[int]]) -> tuple[int, ...]:
    scores = {number: 0.0 for number in range(KENO8_MIN_NUMBER, KENO8_MAX_NUMBER + 1)}
    for ranking in rankings:
        for rank, number in enumerate(ranking, start=1):
            scores[int(number)] += 1.0 / (rank + 20.0)
    return tuple(sorted(scores, key=lambda number: (-scores[number], number)))


def build_current_panel(sources: Sequence[NumberSource], config: Stage104Config) -> dict[str, Event]:
    current = {}
    actual = frozenset(config.extra_actual_numbers)
    for source in sources:
        if source.name in SOURCE_NAMES:
            current[source.name] = Event(source.period, source.name, tuple(source.ranked_numbers), actual)
    for fused_name, members in FUSED_SPECS.items():
        if all(name in current for name in members):
            period = current[members[0]].period
            current[fused_name] = Event(period, fused_name, rrf_rank([current[name].ranked for name in members]), actual)
    return current


def strategy_specs() -> tuple[Strategy, ...]:
    return (
        Strategy("base_xuan5", "top5 single"),
        Strategy("shift_minus_xuan5", "top5 shifted -1"),
        Strategy("shift_plus_xuan5", "top5 shifted +1"),
        Strategy("base_pm_pack_xuan5", "base plus all-minus/all-plus"),
        Strategy("one_swap_pm_xuan5", "base plus one +/-1 replacement"),
        Strategy("two_swap_pm_budget20_xuan5", "best <=20 tickets with up to two neighbor replacements"),
        Strategy("halo_pool6_xuan5", "xuan5 fushi on top6 halo"),
        Strategy("halo_pool7_xuan5", "xuan5 fushi on top7 halo"),
        Strategy("halo_xuan7_single", "one xuan7 ticket from top7 halo"),
        Strategy("halo_xuan8_single", "one xuan8 ticket from top8 halo"),
    )


def evaluate_panel(
    events_by_model: Mapping[str, Sequence[Event]],
    strategies: Sequence[Strategy],
    eval_periods: int,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for model, events in events_by_model.items():
        scoped = scope_events(events, eval_periods)
        for strategy in strategies:
            rows = [evaluate_strategy(event, strategy.name) for event in scoped]
            out[f"{model}::{strategy.name}"] = summary_row(model, strategy, rows, scoped)
    return out


def scope_events(events: Sequence[Event], eval_periods: int) -> tuple[Event, ...]:
    rows = tuple(sorted(events, key=lambda row: int(row.period)))
    if eval_periods <= 0 or len(rows) <= eval_periods:
        return rows
    return rows[-eval_periods:]


def evaluate_strategy(event: Event, strategy_name: str) -> dict[str, Any]:
    grouped = strategy_tickets(event.ranked, strategy_name)
    row = {"stake": 0.0, "gross": 0.0, "net": 0.0, "net_no_top": 0.0, "best_hits": 0, "ticket_count": 0}
    for play, tickets in grouped.items():
        ev = evaluate_tickets(tickets, event.actual, play=play)
        top = top_prize_gross(tickets, event.actual, play)
        row["stake"] += ev.stake
        row["gross"] += ev.gross_prize
        row["net"] += ev.net_profit
        row["net_no_top"] += ev.gross_prize - top - ev.stake
        row["ticket_count"] += len(tickets)
        row["best_hits"] = max(row["best_hits"], best_hits(tickets, event.actual))
    return row


def strategy_tickets(ranked: Sequence[int], name: str) -> dict[str, tuple[tuple[int, ...], ...]]:
    base = tuple(int(number) for number in ranked[:5])
    score = rank_score(ranked)
    if name == "base_xuan5":
        return {"xuan5": dedupe((base,))}
    if name == "shift_minus_xuan5":
        return {"xuan5": dedupe((shift_ticket(base, -1),))}
    if name == "shift_plus_xuan5":
        return {"xuan5": dedupe((shift_ticket(base, 1),))}
    if name == "base_pm_pack_xuan5":
        return {"xuan5": dedupe((base, shift_ticket(base, -1), shift_ticket(base, 1)))}
    if name == "one_swap_pm_xuan5":
        return {"xuan5": top_tickets(one_swap_tickets(base), score, 11)}
    if name == "two_swap_pm_budget20_xuan5":
        return {"xuan5": top_tickets(two_swap_tickets(base), score, 20)}
    if name == "halo_pool6_xuan5":
        return {"xuan5": fushi(halo_pool(base, score, 6), 5)}
    if name == "halo_pool7_xuan5":
        return {"xuan5": fushi(halo_pool(base, score, 7), 5)}
    if name == "halo_xuan7_single":
        return {"xuan7": dedupe((tuple(halo_pool(base, score, 7)),))}
    if name == "halo_xuan8_single":
        return {"xuan8": dedupe((tuple(halo_pool(base, score, 8)),))}
    raise ValueError(f"unknown strategy: {name}")


def rank_score(ranked: Sequence[int]) -> dict[int, float]:
    size = len(ranked)
    return {int(number): float(size - rank + 1) for rank, number in enumerate(ranked, start=1)}


def shift_ticket(ticket: Sequence[int], delta: int) -> tuple[int, ...]:
    shifted = [min(KENO8_MAX_NUMBER, max(KENO8_MIN_NUMBER, int(number) + delta)) for number in ticket]
    if len(set(shifted)) != len(ticket):
        return tuple(sorted(set(shifted + list(ticket)))[: len(ticket)])
    return tuple(sorted(shifted))


def one_swap_tickets(base: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    rows = [tuple(sorted(base))]
    base_values = tuple(int(number) for number in base)
    for index, number in enumerate(base_values):
        for neighbor in neighbors(number, 1):
            values = list(base_values)
            values[index] = neighbor
            if len(set(values)) == len(base_values):
                rows.append(tuple(sorted(values)))
    return dedupe(rows)


def two_swap_tickets(base: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    rows = list(one_swap_tickets(base))
    base_values = tuple(int(number) for number in base)
    for left, right in combinations(range(len(base_values)), 2):
        for left_value, right_value in product(neighbors(base_values[left], 1), neighbors(base_values[right], 1)):
            values = list(base_values)
            values[left] = left_value
            values[right] = right_value
            if len(set(values)) == len(base_values):
                rows.append(tuple(sorted(values)))
    return dedupe(rows)


def neighbors(number: int, radius: int) -> tuple[int, ...]:
    values = []
    for delta in range(-radius, radius + 1):
        if delta == 0:
            continue
        candidate = int(number) + delta
        if KENO8_MIN_NUMBER <= candidate <= KENO8_MAX_NUMBER:
            values.append(candidate)
    return tuple(values)


def halo_pool(base: Sequence[int], score: Mapping[int, float], size: int) -> tuple[int, ...]:
    values = set(int(number) for number in base)
    for number in base:
        values.update(neighbors(int(number), 1))
    if len(values) < size:
        for number in sorted(score, key=lambda item: (-score[item], item)):
            values.add(int(number))
            if len(values) >= size:
                break
    ranked = sorted(values, key=lambda number: (-score.get(number, 0.0), number))
    return tuple(ranked[:size])


def fushi(pool: Sequence[int], size: int) -> tuple[tuple[int, ...], ...]:
    return dedupe(tuple(tuple(sorted(combo)) for combo in combinations(pool, size)))


def top_tickets(
    tickets: Sequence[Sequence[int]],
    score: Mapping[int, float],
    limit: int,
) -> tuple[tuple[int, ...], ...]:
    rows = dedupe(tickets)
    return tuple(sorted(rows, key=lambda ticket: (-sum(score.get(number, 0.0) for number in ticket), ticket))[:limit])


def dedupe(tickets: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(sorted({tuple(sorted(int(number) for number in ticket)) for ticket in tickets}))


def top_prize_gross(tickets: Sequence[Sequence[int]], actual: frozenset[int], play: str) -> float:
    size = int(play.replace("xuan", ""))
    prize = prize_for_hits(play, size)
    if prize < 1000.0:
        return 0.0
    return float(sum(1 for ticket in tickets if len(set(ticket) & actual) == size) * prize)


def best_hits(tickets: Sequence[Sequence[int]], actual: frozenset[int]) -> int:
    return max((len(set(ticket) & actual) for ticket in tickets), default=0)


def summary_row(
    model: str,
    strategy: Strategy,
    rows: Sequence[Mapping[str, Any]],
    events: Sequence[Event],
) -> dict[str, Any]:
    stake = np.asarray([float(row["stake"]) for row in rows], dtype=np.float64)
    net = np.asarray([float(row["net"]) for row in rows], dtype=np.float64)
    no_top = np.asarray([float(row["net_no_top"]) for row in rows], dtype=np.float64)
    hits = np.asarray([float(row["best_hits"]) for row in rows], dtype=np.float64)
    total_stake = float(stake.sum())
    return {
        "model": model,
        "strategy": strategy.name,
        "label": strategy.label,
        "periods": len(rows),
        "first_period": events[0].period if events else None,
        "last_period": events[-1].period if events else None,
        "total_stake": round(total_stake, 4),
        "total_net": round(float(net.sum()), 4),
        "roi": round(float(net.sum() / total_stake), 6) if total_stake else 0.0,
        "total_net_no_top": round(float(no_top.sum()), 4),
        "no_top_roi": round(float(no_top.sum() / total_stake), 6) if total_stake else 0.0,
        "positive_periods": int(np.sum(net > 0)),
        "avg_tickets": round(float(np.mean([row["ticket_count"] for row in rows])), 6) if rows else 0.0,
        "avg_best_hits": round(float(hits.mean()), 6) if rows else 0.0,
        "ge3_periods": int(np.sum(hits >= 3)),
        "ge4_periods": int(np.sum(hits >= 4)),
        "ge5_periods": int(np.sum(hits >= 5)),
        "max_drawdown": round(float(max_drawdown(net)), 4),
        "best_period_net": round(float(net.max(initial=0.0)), 4),
    }


def max_drawdown(net_values: Sequence[float]) -> float:
    cumulative = 0.0
    peak = 0.0
    worst = 0.0
    for value in net_values:
        cumulative += float(value)
        peak = max(peak, cumulative)
        worst = max(worst, peak - cumulative)
    return worst


def near_miss_diagnostics(
    events_by_model: Mapping[str, Sequence[Event]],
    eval_periods: int,
) -> dict[str, Any]:
    out = {}
    for model, events in events_by_model.items():
        scoped = scope_events(events, eval_periods)
        rows = [near_row(event) for event in scoped]
        out[model] = near_summary(model, rows, scoped)
    return out


def near_row(event: Event) -> dict[str, Any]:
    base = tuple(event.ranked[:5])
    halo1 = halo_set(base, 1)
    halo2 = halo_set(base, 2)
    actual = set(event.actual)
    return {
        "exact_hits": len(set(base) & actual),
        "halo1_hits": len(halo1 & actual),
        "halo2_hits": len(halo2 & actual),
        "near1_only_hits": len((halo1 - set(base)) & actual),
        "halo1_size": len(halo1),
        "halo2_size": len(halo2),
    }


def near_summary(model: str, rows: Sequence[Mapping[str, Any]], events: Sequence[Event]) -> dict[str, Any]:
    exact = np.asarray([row["exact_hits"] for row in rows], dtype=np.float64)
    halo1 = np.asarray([row["halo1_hits"] for row in rows], dtype=np.float64)
    halo2 = np.asarray([row["halo2_hits"] for row in rows], dtype=np.float64)
    size1 = np.asarray([row["halo1_size"] for row in rows], dtype=np.float64)
    size2 = np.asarray([row["halo2_size"] for row in rows], dtype=np.float64)
    return {
        "model": model,
        "periods": len(rows),
        "first_period": events[0].period if events else None,
        "last_period": events[-1].period if events else None,
        "avg_exact_hits": round(float(exact.mean()), 6) if rows else 0.0,
        "avg_halo1_hits": round(float(halo1.mean()), 6) if rows else 0.0,
        "avg_halo2_hits": round(float(halo2.mean()), 6) if rows else 0.0,
        "avg_near1_only_hits": round(float(np.mean([row["near1_only_hits"] for row in rows])), 6) if rows else 0.0,
        "avg_halo1_size": round(float(size1.mean()), 6) if rows else 0.0,
        "avg_halo2_size": round(float(size2.mean()), 6) if rows else 0.0,
        "halo1_random_expected": round(float(size1.mean() * 0.25), 6) if rows else 0.0,
        "halo2_random_expected": round(float(size2.mean() * 0.25), 6) if rows else 0.0,
        "halo1_lift": round(float(halo1.mean() - size1.mean() * 0.25), 6) if rows else 0.0,
        "halo2_lift": round(float(halo2.mean() - size2.mean() * 0.25), 6) if rows else 0.0,
    }


def halo_set(base: Sequence[int], radius: int) -> set[int]:
    values = set(int(number) for number in base)
    for number in base:
        for delta in range(-radius, radius + 1):
            candidate = int(number) + delta
            if KENO8_MIN_NUMBER <= candidate <= KENO8_MAX_NUMBER:
                values.add(candidate)
    return values


def forward_panel(
    current: Mapping[str, Event],
    strategies: Sequence[Strategy],
    config: Stage104Config,
) -> dict[str, Any]:
    rows = {}
    for model in SOURCE_NAMES:
        if model not in current:
            continue
        event = current[model]
        rows[model] = {
            strategy.name: forward_strategy(event, strategy.name)
            for strategy in strategies
        }
    manual = manual_pool_eval(config)
    return {"extra_actual_period": config.extra_actual_period, "models": rows, "manual_pool": manual}


def forward_strategy(event: Event, strategy_name: str) -> dict[str, Any]:
    tickets = strategy_tickets(event.ranked, strategy_name)
    row = evaluate_strategy(event, strategy_name) if event.actual else None
    return {
        "rank_top5": list(event.ranked[:5]),
        "tickets_by_play": {play: [list(ticket) for ticket in values] for play, values in tickets.items()},
        "evaluation": row,
    }


def manual_pool_eval(config: Stage104Config) -> dict[str, Any] | None:
    if not config.manual_pool:
        return None
    tickets = fushi(config.manual_pool, 5)
    actual = frozenset(config.extra_actual_numbers)
    row = evaluate_tickets(tickets, actual, play="xuan5") if actual else None
    return {
        "pool": list(config.manual_pool),
        "halo1": sorted(halo_set(config.manual_pool, 1)),
        "pool_hits": sorted(set(config.manual_pool) & actual),
        "halo1_hits": sorted(halo_set(config.manual_pool, 1) & actual),
        "ticket_count": len(tickets),
        "stake": len(tickets) * BASE_STAKE,
        "evaluation": row.__dict__ if row else None,
    }


def payload_for(
    config: Stage104Config,
    events: Mapping[str, Sequence[Event]],
    metrics: Mapping[str, Mapping[str, Any]],
    diagnostics: Mapping[str, Any],
    forward: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "stage": "stage104_mainline_neighbor_purchase",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(config),
        "source_scope": {name: scope_payload(rows) for name, rows in events.items()},
        "near_miss_diagnostics": diagnostics,
        "strategy_metrics": metrics,
        "top_by_no_top_roi": top_rows(metrics, "no_top_roi"),
        "top_by_roi": top_rows(metrics, "roi"),
        "forward": forward,
        "verdict": verdict(metrics, diagnostics),
    }


def config_payload(config: Stage104Config) -> dict[str, Any]:
    return {
        "config_path": str(config.config_path),
        "output_dir": str(config.output_dir),
        "eval_periods": config.eval_periods,
        "source_names": list(SOURCE_NAMES),
        "fused_specs": {key: list(value) for key, value in FUSED_SPECS.items()},
        "extra_actual_period": config.extra_actual_period,
        "extra_actual_numbers": list(config.extra_actual_numbers),
        "manual_pool": list(config.manual_pool),
    }


def scope_payload(rows: Sequence[Event]) -> dict[str, Any]:
    return {
        "periods": len(rows),
        "first_period": rows[0].period if rows else None,
        "last_period": rows[-1].period if rows else None,
    }


def top_rows(metrics: Mapping[str, Mapping[str, Any]], key: str) -> list[dict[str, Any]]:
    rows = sorted(metrics.values(), key=lambda row: (-float(row[key]), -float(row["total_net"]), row["model"], row["strategy"]))
    return [dict(row) for row in rows[:15]]


def verdict(metrics: Mapping[str, Mapping[str, Any]], diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    best = max(metrics.values(), key=lambda row: (float(row["no_top_roi"]), float(row["total_net_no_top"])))
    positive = [row for row in metrics.values() if float(row["total_net_no_top"]) > 0]
    return {
        "production_allowed": False,
        "best_no_top": f"{best['model']}::{best['strategy']}",
        "best_no_top_roi": best["no_top_roi"],
        "positive_no_top_count": len(positive),
        "near_miss_helped": any(float(row["halo1_lift"]) > 0.1 for row in diagnostics.values()),
        "recommendation": recommendation(best),
    }


def recommendation(best: Mapping[str, Any]) -> str:
    if float(best["total_net_no_top"]) > 0:
        return "neighbor strategy has a positive slice, but remains shadow-only until block/null audit rules out variance"
    return "neighbor expansion increases coverage perception but does not convert into stable purchase ROI"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage104_mainline_neighbor_purchase_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage104_mainline_neighbor_purchase_summary.md").write_text(
        markdown(payload),
        encoding="utf-8",
    )


def parse_number_list(raw: str) -> tuple[int, ...]:
    if not raw:
        return ()
    values = tuple(int(part.strip()) for part in raw.replace("，", ",").split(",") if part.strip())
    if any(number < KENO8_MIN_NUMBER or number > KENO8_MAX_NUMBER for number in values):
        raise ValueError(f"number out of range in list: {raw}")
    return values


def parse_extra_actual(raw: str) -> tuple[str, tuple[int, ...]]:
    if not raw:
        return None, ()
    period, _, numbers = raw.partition(":")
    if not period or not numbers:
        raise ValueError("--extra-actual must look like PERIOD:n1,n2,...")
    values = parse_number_list(numbers)
    if len(values) != 20:
        raise ValueError(f"extra actual needs 20 numbers, got {len(values)}")
    return period, values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "keno8.yaml")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-periods", type=int, default=240)
    parser.add_argument("--extra-actual", default="")
    parser.add_argument("--manual-pool", default="")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Stage104Config:
    period, numbers = parse_extra_actual(args.extra_actual)
    return Stage104Config(
        config_path=args.config,
        output_dir=args.output_dir,
        eval_periods=int(args.eval_periods),
        extra_actual_period=period,
        extra_actual_numbers=numbers,
        manual_pool=parse_number_list(args.manual_pool),
    )


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
