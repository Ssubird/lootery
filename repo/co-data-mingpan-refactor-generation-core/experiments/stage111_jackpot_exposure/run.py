"""Stage111 - fixed-budget jackpot exposure planner.

This experiment does not estimate positive EV. It combines existing mainline,
residual, fusion, and Stage108 xuan5 tickets into fixed-budget tail-exposure
plans, then audits top-tier events, overlap, and single-win dependence.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import comb
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.evaluation.roi import BASE_STAKE, PLAY_SIZE, evaluate_tickets, prize_for_hits
from experiments.stage108_xuan5_budget_distance import run as s108
from experiments.stage111_jackpot_exposure.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v151_stage111_jackpot_exposure_20260603"
SOURCE_NAMES = s108.SOURCE_NAMES
XUAN5_MODES = ("base_5x", "one_swap5", "two_swap5", "distance5", "halo6")
PLAN_NAMES = (
    "x5_single_5x_10",
    "x5_data_two_swap5_10",
    "x5_data_halo6_12",
    "x5_diverse_all_10",
    "x5_diverse_all_20",
    "x8_data_top8_2",
    "x8_multi_source_8",
    "hybrid_x5_10_x8_2",
    "hybrid_diverse_x5_10_x8_8",
)
RECENT_BLOCK = 60


@dataclass(frozen=True)
class Config:
    config_path: Path = ROOT / "config" / "keno8.yaml"
    output_dir: Path = DEFAULT_OUTPUT
    recent_periods: int = 240
    long_periods: int = 720
    extra_actual_period: str | None = None
    extra_actual_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class Leg:
    play: str
    tickets: tuple[tuple[int, ...], ...]
    multiplier: int = 1
    label: str = ""


@dataclass(frozen=True)
class PeriodContext:
    period: str
    actual: frozenset[int]
    lookup: Mapping[str, s108.s104.Event]
    past: tuple[s108.s104.Event, ...]


@dataclass(frozen=True)
class PeriodArtifacts:
    data_top5: tuple[int, ...]
    data_two_swap5: tuple[tuple[int, ...], ...]
    data_halo6: tuple[tuple[int, ...], ...]
    diverse5: tuple[tuple[int, ...], ...]
    diverse10: tuple[tuple[int, ...], ...]
    data_top8: tuple[int, ...]
    source_top8s: tuple[tuple[int, ...], ...]


def run(config: Config) -> dict[str, Any]:
    historical, current = runtime_events(config)
    contexts = historical_contexts(config, historical)
    recent = contexts[-config.recent_periods :]
    long = contexts[-config.long_periods :]
    recent_rows = evaluate_plans(recent)
    long_rows = evaluate_plans(long)
    payload = payload_for(config, recent_rows, long_rows, forward_plans(current, historical))
    write_outputs(payload, config.output_dir)
    return payload


def runtime_events(config: Config) -> tuple[dict[str, tuple[s108.s104.Event, ...]], dict[str, s108.s104.Event]]:
    app_config = s108.s104.load_config(config.config_path)
    source_set = s108.s104.build_runtime_source_set(app_config)
    historical_panel = s108.s104.build_event_panel(source_set.historical)
    current_panel = s108.s104.build_current_panel(
        source_set.current,
        s108.s104.Stage104Config(
            config_path=config.config_path,
            extra_actual_period=config.extra_actual_period,
            extra_actual_numbers=config.extra_actual_numbers,
        ),
    )
    historical = {name: tuple(historical_panel.get(name, ())) for name in SOURCE_NAMES}
    current = {name: current_panel[name] for name in SOURCE_NAMES if name in current_panel}
    return historical, current


def historical_contexts(
    config: Config,
    events_by_source: Mapping[str, Sequence[s108.s104.Event]],
) -> tuple[PeriodContext, ...]:
    lookup = s108.period_lookup(events_by_source)
    base = tuple(sorted(events_by_source.get("data_line", ()), key=lambda row: int(row.period)))
    scoped = base[-config.long_periods :]
    out = []
    for index, event in enumerate(scoped):
        out.append(PeriodContext(event.period, event.actual, lookup.get(event.period, {}), scoped[:index]))
    return tuple(out)


def evaluate_plans(contexts: Sequence[PeriodContext]) -> dict[str, tuple[dict[str, Any], ...]]:
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in PLAN_NAMES}
    for context in contexts:
        artifacts = period_artifacts(context)
        for name in PLAN_NAMES:
            legs = plan_legs(artifacts, name)
            rows[name].append({"period": context.period, "legs": legs_payload(legs), **evaluate_legs(legs, context.actual)})
    return {name: tuple(values) for name, values in rows.items()}


def period_artifacts(context: PeriodContext) -> PeriodArtifacts:
    data_event = require_event(context, "data_line")
    diverse10 = diverse_xuan5(context, 10)
    return PeriodArtifacts(
        data_top5=tuple(sorted(data_event.ranked[:5])),
        data_two_swap5=mode_tickets(context, "data_line", "two_swap5"),
        data_halo6=mode_tickets(context, "data_line", "halo6"),
        diverse5=diverse10[:5],
        diverse10=diverse10,
        data_top8=top8(data_event),
        source_top8s=source_top8s(context),
    )


def plan_legs(artifacts: PeriodArtifacts, name: str) -> tuple[Leg, ...]:
    if name == "x5_single_5x_10":
        return (Leg("xuan5", (artifacts.data_top5,), 5, "data top5 x5"),)
    if name == "x5_data_two_swap5_10":
        return (Leg("xuan5", artifacts.data_two_swap5, 1, "data two_swap5"),)
    if name == "x5_data_halo6_12":
        return (Leg("xuan5", artifacts.data_halo6, 1, "data halo6"),)
    if name == "x5_diverse_all_10":
        return (Leg("xuan5", artifacts.diverse5, 1, "diverse all x5"),)
    if name == "x5_diverse_all_20":
        return (Leg("xuan5", artifacts.diverse10, 1, "diverse all x10"),)
    if name == "x8_data_top8_2":
        return (Leg("xuan8", (artifacts.data_top8,), 1, "data top8"),)
    if name == "x8_multi_source_8":
        return (Leg("xuan8", artifacts.source_top8s, 1, "multi-source top8"),)
    if name == "hybrid_x5_10_x8_2":
        return (
            Leg("xuan5", artifacts.data_two_swap5, 1, "data two_swap5"),
            Leg("xuan8", (artifacts.data_top8,), 1, "data top8"),
        )
    if name == "hybrid_diverse_x5_10_x8_8":
        return (
            Leg("xuan5", artifacts.diverse5, 1, "diverse x5"),
            Leg("xuan8", artifacts.source_top8s, 1, "multi-source top8"),
        )
    raise ValueError(f"unknown plan: {name}")


def require_event(context: PeriodContext, source: str) -> s108.s104.Event:
    event = context.lookup.get(source)
    if event is None:
        raise ValueError(f"missing source {source} for period {context.period}")
    return event


def mode_tickets(context: PeriodContext, source: str, mode: str) -> tuple[tuple[int, ...], ...]:
    event = require_event(context, source)
    ticket_context = s108.TicketContext(event, context.lookup, context.past[-60:], mode)
    return tuple(tuple(ticket) for ticket in s108.tickets_for_mode(ticket_context))


def diverse_xuan5(context: PeriodContext, budget: int) -> tuple[tuple[int, ...], ...]:
    candidates = []
    for source in SOURCE_NAMES:
        if source not in context.lookup:
            continue
        for mode in XUAN5_MODES:
            candidates.extend(mode_tickets(context, source, mode))
    return greedy_diverse(tuple(dict.fromkeys(candidates)), context.lookup, budget)


def greedy_diverse(
    candidates: Sequence[Sequence[int]],
    lookup: Mapping[str, s108.s104.Event],
    budget: int,
) -> tuple[tuple[int, ...], ...]:
    selected: list[tuple[int, ...]] = []
    normalized = [tuple(sorted(set(int(number) for number in ticket))) for ticket in candidates]
    normalized = [ticket for ticket in normalized if len(ticket) == 5]
    while len(selected) < budget and normalized:
        ticket = max(normalized, key=lambda item: diversity_score(item, selected, lookup))
        selected.append(ticket)
        normalized = [item for item in normalized if item != ticket]
    return tuple(selected)


def diversity_score(
    ticket: tuple[int, ...],
    selected: Sequence[tuple[int, ...]],
    lookup: Mapping[str, s108.s104.Event],
) -> float:
    rank_score = -average_rank(ticket, lookup)
    overlap_penalty = max((len(set(ticket) & set(row)) for row in selected), default=0)
    zone_bonus = len({(number - 1) // 10 for number in ticket}) * 0.05
    return float(rank_score - 2.0 * overlap_penalty + zone_bonus)


def average_rank(ticket: Sequence[int], lookup: Mapping[str, s108.s104.Event]) -> float:
    ranks = []
    for event in lookup.values():
        positions = {number: index for index, number in enumerate(event.ranked, start=1)}
        ranks.append(np.mean([positions.get(number, 80) for number in ticket]))
    return float(np.mean(ranks)) if ranks else 80.0


def top8(event: s108.s104.Event) -> tuple[int, ...]:
    return tuple(sorted(int(number) for number in event.ranked[:8]))


def source_top8s(context: PeriodContext) -> tuple[tuple[int, ...], ...]:
    rows = [top8(context.lookup[source]) for source in SOURCE_NAMES if source in context.lookup]
    return tuple(dict.fromkeys(rows))


def evaluate_legs(legs: Sequence[Leg], actual: frozenset[int]) -> dict[str, Any]:
    stake = gross = top_gross = 0.0
    best_hits = 0
    top_events = 0
    xuan5_tickets: list[tuple[int, ...]] = []
    for leg in legs:
        ev = evaluate_tickets(leg.tickets, actual, play=leg.play, multiplier=leg.multiplier)
        stake += float(ev.stake)
        gross += float(ev.gross_prize)
        leg_top, leg_best, leg_events = top_stats(leg, actual)
        top_gross += leg_top
        best_hits = max(best_hits, leg_best)
        top_events += leg_events
        if leg.play == "xuan5":
            xuan5_tickets.extend(leg.tickets)
    net = gross - stake
    return {
        "stake": round(stake, 4),
        "gross": round(gross, 4),
        "net": round(net, 4),
        "net_no_top": round(gross - top_gross - stake, 4),
        "best_hits": int(best_hits),
        "top_events": int(top_events),
        "ticket_count": int(sum(len(leg.tickets) for leg in legs)),
        "avg_xuan5_overlap": round(avg_overlap(xuan5_tickets), 6),
        "unique_numbers": int(len(set(number for leg in legs for ticket in leg.tickets for number in ticket))),
    }


def top_stats(leg: Leg, actual: frozenset[int]) -> tuple[float, int, int]:
    size = PLAY_SIZE[leg.play]
    gross = 0.0
    best = 0
    events = 0
    for ticket in leg.tickets:
        hits = len(set(ticket) & actual)
        best = max(best, hits)
        if hits == size:
            events += 1
            gross += prize_for_hits(leg.play, hits, leg.multiplier)
    return float(gross), best, events


def avg_overlap(tickets: Sequence[Sequence[int]]) -> float:
    if len(tickets) < 2:
        return 0.0
    overlaps = []
    for left in range(len(tickets)):
        for right in range(left + 1, len(tickets)):
            overlaps.append(len(set(tickets[left]) & set(tickets[right])))
    return float(np.mean(overlaps)) if overlaps else 0.0


def legs_payload(legs: Sequence[Leg]) -> list[dict[str, Any]]:
    return [
        {
            "play": leg.play,
            "multiplier": leg.multiplier,
            "label": leg.label,
            "tickets": [list(ticket) for ticket in leg.tickets],
        }
        for leg in legs
    ]


def summarize_rows(rows_by_plan: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, dict[str, Any]]:
    return {name: summarize(name, tuple(rows)) for name, rows in rows_by_plan.items()}


def summarize(name: str, rows: tuple[Mapping[str, Any], ...]) -> dict[str, Any]:
    stake = np.asarray([float(row["stake"]) for row in rows], dtype=np.float64)
    net = np.asarray([float(row["net"]) for row in rows], dtype=np.float64)
    top = np.asarray([float(row["top_events"]) for row in rows], dtype=np.float64)
    total_stake = float(stake.sum())
    return {
        "name": name,
        "periods": len(rows),
        "total_stake": round(total_stake, 4),
        "total_net": round(float(net.sum()), 4),
        "roi": ratio(float(net.sum()), total_stake),
        "total_net_no_top": round(float(sum(float(row["net_no_top"]) for row in rows)), 4),
        "no_top_roi": ratio(float(sum(float(row["net_no_top"]) for row in rows)), total_stake),
        "top_event_periods": int(np.count_nonzero(top)),
        "top_event_count": int(top.sum()),
        "breakeven_periods": int(np.count_nonzero(net >= 0)),
        "best_period_net": round(float(net.max()), 4) if len(net) else 0.0,
        "best_win_share": best_win_share(net),
        "remove_best_roi": remove_best_roi(net, stake),
        "max_drawdown": round(float(s108.s104.max_drawdown(net)), 4),
        "avg_stake": round(float(stake.mean()), 4) if len(stake) else 0.0,
        "avg_ticket_count": round(float(np.mean([row["ticket_count"] for row in rows])), 6) if rows else 0.0,
        "avg_unique_numbers": round(float(np.mean([row["unique_numbers"] for row in rows])), 6) if rows else 0.0,
        "avg_xuan5_overlap": round(float(np.mean([row["avg_xuan5_overlap"] for row in rows])), 6) if rows else 0.0,
    }


def ratio(value: float, denom: float) -> float:
    return round(float(value / denom), 6) if denom else 0.0


def best_win_share(net: np.ndarray) -> float:
    total = float(net.sum())
    best = float(net.max()) if len(net) else 0.0
    return round(float(best / total), 6) if total > 0 and best > 0 else 0.0


def remove_best_roi(net: np.ndarray, stake: np.ndarray) -> float:
    if len(net) <= 1:
        return 0.0
    best_index = int(np.argmax(net))
    return ratio(float(np.delete(net, best_index).sum()), float(np.delete(stake, best_index).sum()))


def top_rows(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in sorted(
            metrics.values(),
            key=lambda row: (
                -int(row["top_event_periods"]),
                -float(row["avg_unique_numbers"]),
                float(row["avg_xuan5_overlap"]),
                -float(row["remove_best_roi"]),
                row["name"],
            ),
        )
    ]


def forward_plans(
    current: Mapping[str, s108.s104.Event],
    historical: Mapping[str, Sequence[s108.s104.Event]],
) -> dict[str, Any]:
    if "data_line" not in current:
        return {}
    period = current["data_line"].period
    context = PeriodContext(period, frozenset(current["data_line"].actual), current, tuple(historical.get("data_line", ())[-60:]))
    artifacts = period_artifacts(context)
    return {name: forward_payload(plan_legs(artifacts, name)) for name in PLAN_NAMES}


def forward_payload(legs: Sequence[Leg]) -> dict[str, Any]:
    stake = sum(BASE_STAKE * leg.multiplier * len(leg.tickets) for leg in legs)
    return {
        "stake": float(stake),
        "leg_count": len(legs),
        "ticket_count": sum(len(leg.tickets) for leg in legs),
        "top_prob_approx": top_probability_approx(legs),
        "legs": legs_payload(legs),
    }


def top_probability_approx(legs: Sequence[Leg]) -> float:
    miss = 1.0
    for leg in legs:
        p = single_top_probability(leg.play)
        miss *= (1.0 - p) ** len(leg.tickets)
    return float(1.0 - miss)


def single_top_probability(play: str) -> float:
    size = PLAY_SIZE[play]
    return float(comb(20, size) / comb(80, size))


def random_baseline() -> list[dict[str, float | str]]:
    rows = []
    for play, tickets in (("xuan5", 1), ("xuan5", 5), ("xuan5", 10), ("xuan8", 1), ("xuan8", 4)):
        prob = 1.0 - (1.0 - single_top_probability(play)) ** tickets
        rows.append(
            {
                "play": play,
                "tickets": tickets,
                "top_prob": prob,
                "expected_gap": 1.0 / prob if prob else float("inf"),
                "stake": float(BASE_STAKE * tickets),
            }
        )
    return rows


def payload_for(
    config: Config,
    recent_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    long_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    forward: Mapping[str, Any],
) -> dict[str, Any]:
    recent_metrics = summarize_rows(recent_rows)
    long_metrics = summarize_rows(long_rows)
    return {
        "stage": "stage111_jackpot_exposure",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(config),
        "random_baseline": random_baseline(),
        "recent_metrics": recent_metrics,
        "long_metrics": long_metrics,
        "top_recent": top_rows(recent_metrics),
        "top_long": top_rows(long_metrics),
        "block_audit": {name: block_rows(rows) for name, rows in recent_rows.items()},
        "forward": forward,
        "verdict": verdict(recent_metrics),
    }


def block_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    blocks = []
    for start in range(0, len(rows), RECENT_BLOCK):
        chunk = tuple(rows[start : start + RECENT_BLOCK])
        block = summarize("block", chunk)
        block.update({"block": len(blocks) + 1, "first_period": chunk[0]["period"], "last_period": chunk[-1]["period"]})
        blocks.append(block)
    return blocks


def verdict(metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(metrics.values())
    exposure = max(rows, key=lambda row: (row["top_event_periods"], row["avg_unique_numbers"]))
    overlap = min(rows, key=lambda row: (row["avg_xuan5_overlap"], -row["top_event_periods"]))
    return {
        "production_allowed": False,
        "best_exposure_recent": exposure["name"],
        "lowest_overlap_recent": overlap["name"],
        "recommendation": "shadow-only jackpot exposure planner; use fixed budgets and never treat tail hits as positive EV",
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


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage111_jackpot_exposure_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage111_jackpot_exposure_summary.md").write_text(markdown(payload), encoding="utf-8")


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
