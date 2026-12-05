"""Stage108 - budgeted xuan5 distance portfolios for hit5 waiting time."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from math import comb
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.roi import evaluate_tickets
from experiments.stage104_mainline_neighbor_purchase import run as s104
from experiments.stage107_xuan5_micro_adjust import run as s107
from experiments.stage108_xuan5_budget_distance.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v147_stage108_xuan5_budget_distance_20260602"
SOURCE_NAMES = ("data_line", "fusion_line", "residual_attention_line", "rrf_fusion_residual_ml")
MODES = ("base_5x", "one_swap5", "two_swap5", "distance5", "distance6", "halo6")
RECENT_BLOCK = 60
BREAKEVEN_WINDOW = 90


@dataclass(frozen=True)
class Config:
    config_path: Path = ROOT / "config" / "keno8.yaml"
    output_dir: Path = DEFAULT_OUTPUT
    recent_periods: int = 240
    long_periods: int = 720
    extra_actual_period: str | None = None
    extra_actual_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class Strategy:
    name: str
    source: str
    mode: str


@dataclass(frozen=True)
class TicketContext:
    event: s104.Event
    source_lookup: Mapping[str, s104.Event]
    past_events: tuple[s104.Event, ...]
    mode: str


@dataclass(frozen=True)
class SummaryContext:
    name: str
    rows: tuple[Mapping[str, Any], ...]
    periods: tuple[str, ...]


@dataclass(frozen=True)
class EventEvalContext:
    strategy: Strategy
    event: s104.Event
    source_lookup: Mapping[str, s104.Event]
    past_events: tuple[s104.Event, ...]


@dataclass(frozen=True)
class PayloadContext:
    config: Config
    recent: Mapping[str, Mapping[str, Any]]
    long: Mapping[str, Mapping[str, Any]]
    recent_rows: Mapping[str, Sequence[Mapping[str, Any]]]
    forward: Mapping[str, Any]


def run(config: Config) -> dict[str, Any]:
    historical = historical_events(config)
    current = current_events(config)
    strategies = strategy_specs()
    long_rows = evaluate_strategies(historical, strategies, config.long_periods)
    recent_rows = trim_rows(long_rows, config.recent_periods)
    long_metrics = summarize_all(long_rows)
    recent_metrics = summarize_all(recent_rows)
    forward = forward_rows(current, historical, strategies)
    payload = payload_for(PayloadContext(config, recent_metrics, long_metrics, recent_rows, forward))
    write_outputs(payload, config.output_dir)
    return payload


def historical_events(config: Config) -> dict[str, tuple[s104.Event, ...]]:
    source_set = s104.build_runtime_source_set(s104.load_config(config.config_path))
    events = s104.build_event_panel(source_set.historical)
    return {name: tuple(events.get(name, ())) for name in SOURCE_NAMES}


def current_events(config: Config) -> dict[str, s104.Event]:
    source_set = s104.build_runtime_source_set(s104.load_config(config.config_path))
    current = s104.build_current_panel(
        source_set.current,
        s104.Stage104Config(
            config_path=config.config_path,
            extra_actual_period=config.extra_actual_period,
            extra_actual_numbers=config.extra_actual_numbers,
        ),
    )
    return {name: current[name] for name in SOURCE_NAMES if name in current}


def strategy_specs() -> tuple[Strategy, ...]:
    return tuple(Strategy(f"{source}::{mode}", source, mode) for source in SOURCE_NAMES for mode in MODES)


def evaluate_strategies(
    events_by_source: Mapping[str, Sequence[s104.Event]],
    strategies: Sequence[Strategy],
    period_limit: int,
) -> dict[str, tuple[dict[str, Any], ...]]:
    by_period = period_lookup(events_by_source)
    out = {}
    for strategy in strategies:
        events = s104.scope_events(events_by_source.get(strategy.source, ()), period_limit)
        rows = [
            evaluate_event(EventEvalContext(strategy, event, by_period.get(event.period, {}), tuple(events[:index])))
            for index, event in enumerate(events)
        ]
        out[strategy.name] = tuple(rows)
    return out


def period_lookup(events_by_source: Mapping[str, Sequence[s104.Event]]) -> dict[str, dict[str, s104.Event]]:
    out: dict[str, dict[str, s104.Event]] = {}
    for source, events in events_by_source.items():
        for event in events:
            out.setdefault(event.period, {})[source] = event
    return out


def evaluate_event(context: EventEvalContext) -> dict[str, Any]:
    tickets = tickets_for_mode(
        TicketContext(context.event, context.source_lookup, context.past_events, context.strategy.mode)
    )
    return {"period": context.event.period, "tickets": tickets, **evaluate_xuan5(tickets, context.event.actual)}


def tickets_for_mode(context: TicketContext) -> tuple[tuple[int, ...], ...]:
    base = tuple(context.event.ranked[:5])
    score = s104.rank_score(context.event.ranked)
    if context.mode == "base_5x":
        return tuple(tuple(sorted(base)) for _ in range(5))
    if context.mode == "one_swap5":
        return s104.top_tickets(s104.one_swap_tickets(base), score, 5)
    if context.mode == "two_swap5":
        return s104.top_tickets(s104.two_swap_tickets(base), score, 5)
    if context.mode == "distance5":
        return distance_tickets(context, 5)
    if context.mode == "distance6":
        return distance_tickets(context, 6)
    if context.mode == "halo6":
        return s104.fushi(s104.halo_pool(base, score, 6), 5)
    raise ValueError(f"unknown mode: {context.mode}")


def distance_tickets(context: TicketContext, budget: int) -> tuple[tuple[int, ...], ...]:
    base = tuple(context.event.ranked[:5])
    rows = [
        tuple(sorted(base)),
        s104.shift_ticket(base, -1),
        s104.shift_ticket(base, 1),
        slot_ticket(context),
    ]
    rows.extend(s104.one_swap_tickets(base))
    return tuple(dict.fromkeys(tuple(sorted(ticket)) for ticket in rows))[:budget]


def slot_ticket(context: TicketContext) -> tuple[int, ...]:
    ticket_context = s107.TicketContext(context.event, "slot60", context.past_events, context.source_lookup)
    return s107.tickets_for_variant(ticket_context)[0]


def evaluate_xuan5(tickets: Sequence[Sequence[int]], actual: frozenset[int]) -> dict[str, float]:
    ev = evaluate_tickets(tickets, actual, play="xuan5")
    hits = [len(set(ticket) & actual) for ticket in tickets]
    return {
        "stake": float(ev.stake),
        "gross": float(ev.gross_prize),
        "net": float(ev.net_profit),
        "best_hits": float(max(hits, default=0)),
        "hit5": float(any(hit == 5 for hit in hits)),
        "ticket_count": float(len(tickets)),
    }


def trim_rows(
    rows_by_strategy: Mapping[str, Sequence[Mapping[str, Any]]],
    limit: int,
) -> dict[str, tuple[Mapping[str, Any], ...]]:
    return {name: tuple(rows[-limit:]) for name, rows in rows_by_strategy.items()}


def summarize_all(rows_by_strategy: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {name: summarize(SummaryContext(name, tuple(rows), tuple(row["period"] for row in rows))) for name, rows in rows_by_strategy.items()}


def summarize(context: SummaryContext) -> dict[str, Any]:
    stake = np.asarray([float(row["stake"]) for row in context.rows], dtype=np.float64)
    net = np.asarray([float(row["net"]) for row in context.rows], dtype=np.float64)
    hit5 = np.asarray([float(row["hit5"]) for row in context.rows], dtype=np.float64)
    total_stake = float(stake.sum())
    return {
        "name": context.name,
        "periods": len(context.rows),
        "total_stake": round(total_stake, 4),
        "total_net": round(float(net.sum()), 4),
        "roi": round(float(net.sum() / total_stake), 6) if total_stake else 0.0,
        "avg_tickets": round(float(np.mean([row["ticket_count"] for row in context.rows])), 6) if context.rows else 0.0,
        "hit5_periods": int(hit5.sum()),
        "hit5_rate": round(float(hit5.mean()), 6) if len(hit5) else 0.0,
        "max_hit5_gap": max_hit5_gap(hit5),
        "avg_hit5_gap": avg_hit5_gap(hit5),
        "breakeven_90_windows": breakeven_windows(context.rows, BREAKEVEN_WINDOW),
        "max_drawdown": round(float(s104.max_drawdown(net)), 4),
    }


def max_hit5_gap(hit5: Sequence[float]) -> int:
    gap = 0
    worst = 0
    for value in hit5:
        if float(value) > 0:
            worst = max(worst, gap)
            gap = 0
        else:
            gap += 1
    return max(worst, gap)


def avg_hit5_gap(hit5: Sequence[float]) -> float:
    positions = [index for index, value in enumerate(hit5, start=1) if float(value) > 0]
    if len(positions) < 2:
        return float("inf")
    gaps = [right - left for left, right in zip(positions, positions[1:])]
    return round(float(np.mean(gaps)), 4)


def breakeven_windows(rows: Sequence[Mapping[str, Any]], window: int) -> int:
    if len(rows) < window:
        return 0
    count = 0
    nets = [float(row["net"]) for row in rows]
    for start in range(0, len(nets) - window + 1):
        count += int(sum(nets[start : start + window]) >= 0)
    return count


def forward_rows(
    current: Mapping[str, s104.Event],
    historical: Mapping[str, Sequence[s104.Event]],
    strategies: Sequence[Strategy],
) -> dict[str, Any]:
    selected = (
        "data_line::base_5x",
        "data_line::one_swap5",
        "data_line::two_swap5",
        "data_line::distance5",
        "data_line::distance6",
        "data_line::halo6",
    )
    out = {}
    lookup = {name: event for name, event in current.items()}
    for strategy in strategies:
        if strategy.name not in selected or strategy.source not in current:
            continue
        event = current[strategy.source]
        tickets = tickets_for_mode(TicketContext(event, lookup, tuple(historical.get(strategy.source, ())[-60:]), strategy.mode))
        out[strategy.name] = {"tickets": [list(ticket) for ticket in tickets], "evaluation": evaluate_xuan5(tickets, event.actual)}
    return out


def payload_for(context: PayloadContext) -> dict[str, Any]:
    top_recent = top_rows(context.recent)
    top_long = top_rows(context.long)
    return {
        "stage": "stage108_xuan5_budget_distance",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(context.config),
        "random_baseline": random_baseline(),
        "recent_metrics": context.recent,
        "long_metrics": context.long,
        "top_recent": top_recent,
        "top_long": top_long,
        "block_audit": {name: block_rows(rows) for name, rows in context.recent_rows.items()},
        "forward": context.forward,
        "verdict": verdict(top_recent, top_long),
    }


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "config_path": str(config.config_path),
        "output_dir": str(config.output_dir),
        "recent_periods": config.recent_periods,
        "long_periods": config.long_periods,
        "extra_actual_period": config.extra_actual_period,
        "extra_actual_numbers": list(config.extra_actual_numbers),
    }


def random_baseline() -> dict[str, float]:
    p = comb(20, 5) / comb(80, 5)
    p5 = 1.0 - (1.0 - p) ** 5
    return {
        "single_xuan5_hit5_prob": p,
        "five_ticket_hit5_prob_approx": p5,
        "five_ticket_expected_gap_days": 1.0 / p5,
        "one_ticket_5x_expected_gap_days": 1.0 / p,
    }


def top_rows(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in sorted(
            metrics.values(),
            key=lambda row: (-row["hit5_periods"], row["max_hit5_gap"], -row["roi"], row["name"]),
        )
    ]


def block_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    blocks = []
    for start in range(0, len(rows), RECENT_BLOCK):
        chunk = tuple(rows[start : start + RECENT_BLOCK])
        block = summarize(SummaryContext("block", chunk, tuple(row["period"] for row in chunk)))
        block.update({"block": len(blocks) + 1, "first_period": chunk[0]["period"], "last_period": chunk[-1]["period"]})
        blocks.append(block)
    return blocks


def verdict(recent: Sequence[Mapping[str, Any]], long: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    best_recent = recent[0]
    best_long = long[0]
    return {
        "production_allowed": False,
        "best_recent": best_recent["name"],
        "best_recent_hit5_periods": best_recent["hit5_periods"],
        "best_long": best_long["name"],
        "best_long_hit5_periods": best_long["hit5_periods"],
        "block_policy_names": block_policy_names(best_recent["name"], best_long["name"]),
        "recommendation": recommendation(best_recent, best_long),
    }


def block_policy_names(best_recent: str, best_long: str) -> tuple[str, ...]:
    names = ["data_line::base_5x", "data_line::one_swap5", "data_line::distance5", best_recent, best_long]
    return tuple(dict.fromkeys(names))


def recommendation(best_recent: Mapping[str, Any], best_long: Mapping[str, Any]) -> str:
    if int(best_recent["max_hit5_gap"]) <= 90:
        return "recent best meets the 90-day hit5 cadence target, but needs future lock and null correction"
    if int(best_long["max_hit5_gap"]) <= 365:
        return "long best can fit a yearly hit5 target, but not the 90-day target"
    return "budgeted xuan5 distance did not meet the requested hit5 cadence target"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage108_xuan5_budget_distance_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage108_xuan5_budget_distance_summary.md").write_text(markdown(payload), encoding="utf-8")


def parse_extra_actual(raw: str) -> tuple[str | None, tuple[int, ...]]:
    if not raw:
        return None, ()
    period, _, numbers = raw.partition(":")
    values = tuple(int(part) for part in numbers.replace("，", ",").split(",") if part.strip())
    if len(values) != 20:
        raise ValueError(f"extra actual needs 20 numbers, got {len(values)}")
    return period, values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "keno8.yaml")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--recent-periods", type=int, default=240)
    parser.add_argument("--long-periods", type=int, default=720)
    parser.add_argument("--extra-actual", default="")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    period, numbers = parse_extra_actual(args.extra_actual)
    return Config(args.config, args.output_dir, int(args.recent_periods), int(args.long_periods), period, numbers)


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
