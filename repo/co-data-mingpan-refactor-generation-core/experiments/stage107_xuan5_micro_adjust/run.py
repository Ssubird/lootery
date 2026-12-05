"""Stage107 - xuan5 micro-adjustment and source router audit."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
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
from experiments.stage107_xuan5_micro_adjust.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v144_stage107_xuan5_micro_adjust_20260602"
SOURCE_NAMES = ("data_line", "fusion_line", "residual_attention_line", "rrf_fusion_residual_ml")
VARIANTS = ("base", "minus", "plus", "pm3", "one_swap5", "slot60")
ORACLE_VARIANTS = ("base", "minus", "plus", "pm3", "one_swap5", "slot60", "two_swap10")
BLOCK_SIZE = 60
MIN_HISTORY = 20


@dataclass(frozen=True)
class Config:
    config_path: Path = ROOT / "config" / "keno8.yaml"
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = 240
    extra_actual_period: str | None = None
    extra_actual_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class ArmRow:
    period: str
    arm: str
    source: str
    variant: str
    tickets: tuple[tuple[int, ...], ...]
    actual: frozenset[int]
    row: Mapping[str, float]


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str
    arms: tuple[str, ...] = ()
    window: int = 60
    budget: int = 1
    threshold: float = -0.15


@dataclass(frozen=True)
class EvalContext:
    policy: Policy
    arm_rows: Mapping[str, Mapping[str, ArmRow]]
    periods: tuple[str, ...]


@dataclass(frozen=True)
class ArmBuildContext:
    source: str
    variant: str
    events: tuple[s104.Event, ...]
    source_lookup: Mapping[str, s104.Event]


@dataclass(frozen=True)
class TicketContext:
    event: s104.Event
    variant: str
    past_events: tuple[s104.Event, ...]
    source_lookup: Mapping[str, s104.Event]


@dataclass(frozen=True)
class SlotContext:
    event: s104.Event
    past_events: tuple[s104.Event, ...]
    source_lookup: Mapping[str, s104.Event]
    window: int


@dataclass(frozen=True)
class ChooseContext:
    policy: Policy
    arm_rows: Mapping[str, Mapping[str, ArmRow]]
    period: str
    past_periods: tuple[str, ...]


@dataclass(frozen=True)
class OracleContext:
    arm_rows: Mapping[str, Mapping[str, ArmRow]]
    period: str
    candidates: tuple[str, ...]
    budget: int


@dataclass(frozen=True)
class PayloadContext:
    config: Config
    policy_rows: Mapping[str, Sequence[Mapping[str, Any]]]
    oracle_rows: Mapping[str, Sequence[Mapping[str, Any]]]
    periods: tuple[str, ...]
    forward: Mapping[str, Any]


def run(config: Config) -> dict[str, Any]:
    historical = historical_events(config)
    current = current_events(config)
    arm_rows = build_arm_rows(historical, config.eval_periods)
    periods = period_scope(arm_rows, config.eval_periods)
    policies = policy_specs(tuple(arm_rows))
    policy_rows = {policy.name: evaluate_policy(EvalContext(policy, arm_rows, periods)) for policy in policies}
    oracle_rows = oracle_policy_rows(arm_rows, periods)
    forward = forward_rows(current, historical, policies)
    payload = payload_for(PayloadContext(config, policy_rows, oracle_rows, periods, forward))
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


def build_arm_rows(
    events_by_source: Mapping[str, Sequence[s104.Event]],
    eval_periods: int,
) -> dict[str, dict[str, ArmRow]]:
    scoped = {name: s104.scope_events(events, eval_periods) for name, events in events_by_source.items()}
    by_source = {name: {event.period: event for event in events} for name, events in scoped.items()}
    out: dict[str, dict[str, ArmRow]] = {}
    for source, events in scoped.items():
        for variant in VARIANTS:
            arm = f"{source}::{variant}"
            out[arm] = arm_rows_for(ArmBuildContext(source, variant, tuple(events), by_source[source]))
    return out


def arm_rows_for(context: ArmBuildContext) -> dict[str, ArmRow]:
    rows = {}
    for index, event in enumerate(context.events):
        past = context.events[:index]
        tickets = tickets_for_variant(TicketContext(event, context.variant, past, context.source_lookup))
        row = evaluate_xuan5(tickets, event.actual)
        rows[event.period] = ArmRow(
            event.period,
            f"{context.source}::{context.variant}",
            context.source,
            context.variant,
            tickets,
            event.actual,
            row,
        )
    return rows


def tickets_for_variant(context: TicketContext) -> tuple[tuple[int, ...], ...]:
    base = tuple(context.event.ranked[:5])
    if context.variant == "base":
        return s104.dedupe((base,))
    if context.variant == "minus":
        return s104.dedupe((s104.shift_ticket(base, -1),))
    if context.variant == "plus":
        return s104.dedupe((s104.shift_ticket(base, 1),))
    if context.variant == "pm3":
        return s104.dedupe((base, s104.shift_ticket(base, -1), s104.shift_ticket(base, 1)))
    if context.variant == "one_swap5":
        return s104.top_tickets(s104.one_swap_tickets(base), s104.rank_score(context.event.ranked), 5)
    if context.variant == "two_swap10":
        return s104.top_tickets(s104.two_swap_tickets(base), s104.rank_score(context.event.ranked), 10)
    if context.variant == "slot60":
        return s104.dedupe((slot_delta_ticket(SlotContext(context.event, context.past_events, context.source_lookup, 60)),))
    raise ValueError(f"unknown variant: {context.variant}")


def slot_delta_ticket(context: SlotContext) -> tuple[int, ...]:
    deltas = tuple(best_slot_delta(context.past_events[-context.window :], slot) for slot in range(5))
    raw = [bounded(int(context.event.ranked[slot]) + deltas[slot]) for slot in range(5)]
    return fill_unique(raw, context.event.ranked, context.source_lookup)


def best_slot_delta(events: Sequence[s104.Event], slot: int) -> int:
    scores = {delta: 0 for delta in (-1, 0, 1)}
    for event in events:
        actual = set(event.actual)
        for delta in scores:
            scores[delta] += int(bounded(int(event.ranked[slot]) + delta) in actual)
    return sorted(scores, key=lambda delta: (-scores[delta], abs(delta), delta))[0]


def bounded(number: int) -> int:
    return min(s104.KENO8_MAX_NUMBER, max(s104.KENO8_MIN_NUMBER, int(number)))


def fill_unique(
    raw: Sequence[int],
    ranking: Sequence[int],
    source_lookup: Mapping[str, s104.Event],
) -> tuple[int, ...]:
    values: list[int] = []
    for number in raw:
        if number not in values:
            values.append(int(number))
    for number in consensus_fill_order(ranking, source_lookup):
        if len(values) >= 5:
            break
        if number not in values:
            values.append(number)
    return tuple(sorted(values[:5]))


def consensus_fill_order(ranking: Sequence[int], source_lookup: Mapping[str, s104.Event]) -> tuple[int, ...]:
    support = {int(number): 0 for number in ranking[:12]}
    for event in source_lookup.values() if isinstance(source_lookup, dict) else ():
        for number in event.ranked[:12]:
            if int(number) in support:
                support[int(number)] += 1
    return tuple(sorted(support, key=lambda number: (-support[number], -s104.rank_score(ranking).get(number, 0.0), number)))


def evaluate_xuan5(tickets: Sequence[Sequence[int]], actual: frozenset[int]) -> dict[str, float]:
    ev = evaluate_tickets(tickets, actual, play="xuan5")
    top = s104.top_prize_gross(tickets, actual, "xuan5")
    hits = [len(set(ticket) & actual) for ticket in tickets]
    return {
        "stake": float(ev.stake),
        "gross": float(ev.gross_prize),
        "net": float(ev.net_profit),
        "net_no_top": float(ev.gross_prize - top - ev.stake),
        "best_hits": float(max(hits, default=0)),
        "ticket_count": float(len(tickets)),
    }


def period_scope(arm_rows: Mapping[str, Mapping[str, ArmRow]], eval_periods: int) -> tuple[str, ...]:
    periods = sorted({period for rows in arm_rows.values() for period in rows}, key=int)
    return tuple(periods[-eval_periods:])


def policy_specs(arms: tuple[str, ...]) -> tuple[Policy, ...]:
    static = tuple(Policy(f"static::{arm}", "static", (arm,)) for arm in arms)
    routers = (
        Policy("router_no_top_w60_b1", "router", arms, window=60, budget=1, threshold=-0.10),
        Policy("router_no_top_w60_b2", "router", arms, window=60, budget=2, threshold=-0.10),
        Policy("router_hit3_w60_b2", "hit_router", arms, window=60, budget=2, threshold=0.0),
        Policy("router_hit4_w80_b1", "hit4_router", arms, window=80, budget=1, threshold=0.0),
    )
    return static + routers


def evaluate_policy(context: EvalContext) -> tuple[dict[str, Any], ...]:
    out = []
    for index, period in enumerate(context.periods):
        past = context.periods[:index]
        chosen = choose_arms(ChooseContext(context.policy, context.arm_rows, period, past))
        tickets = merge_tickets(context.arm_rows, period, chosen)
        actual = actual_for_period(context.arm_rows, period)
        out.append({"period": period, "arms": chosen, **evaluate_xuan5(tickets, actual)})
    return tuple(out)


def choose_arms(context: ChooseContext) -> tuple[str, ...]:
    if context.policy.kind == "static":
        return tuple(arm for arm in context.policy.arms if context.period in context.arm_rows.get(arm, {}))
    scores = [
        (arm, policy_score(context.policy, context.arm_rows[arm], context.past_periods))
        for arm in context.policy.arms
        if context.period in context.arm_rows.get(arm, {})
    ]
    ranked = sorted((item for item in scores if item[1] > context.policy.threshold), key=lambda item: (-item[1], item[0]))
    return tuple(arm for arm, _ in ranked[: context.policy.budget])


def policy_score(policy: Policy, rows: Mapping[str, ArmRow], past_periods: Sequence[str]) -> float:
    selected = [rows[period].row for period in past_periods[-policy.window :] if period in rows]
    if len(selected) < MIN_HISTORY:
        return -999.0
    if policy.kind == "hit_router":
        return float(np.mean([row["best_hits"] >= 3 for row in selected]))
    if policy.kind == "hit4_router":
        return float(np.mean([row["best_hits"] >= 4 for row in selected]))
    return no_top_score(selected)


def no_top_score(rows: Sequence[Mapping[str, float]]) -> float:
    stake = sum(float(row["stake"]) for row in rows)
    if stake <= 0:
        return -999.0
    no_top = sum(float(row["net_no_top"]) for row in rows)
    drawdown = s104.max_drawdown([float(row["net_no_top"]) for row in rows])
    return float(no_top / stake) - 0.10 * float(drawdown / stake)


def merge_tickets(
    arm_rows: Mapping[str, Mapping[str, ArmRow]],
    period: str,
    chosen: Sequence[str],
) -> tuple[tuple[int, ...], ...]:
    rows = []
    for arm in chosen:
        rows.extend(arm_rows[arm][period].tickets)
    return tuple(dict.fromkeys(tuple(sorted(ticket)) for ticket in rows))


def actual_for_period(arm_rows: Mapping[str, Mapping[str, ArmRow]], period: str) -> frozenset[int]:
    for rows in arm_rows.values():
        if period in rows:
            return rows[period].actual
    raise ValueError(f"missing period: {period}")


def oracle_policy_rows(
    arm_rows: Mapping[str, Mapping[str, ArmRow]],
    periods: Sequence[str],
) -> dict[str, tuple[dict[str, Any], ...]]:
    candidates = tuple(arm for arm in arm_rows if arm.rsplit("::", 1)[-1] in ORACLE_VARIANTS)
    return {
        "oracle_best1_micro": tuple(oracle_row(OracleContext(arm_rows, period, candidates, 1)) for period in periods),
        "oracle_best2_micro": tuple(oracle_row(OracleContext(arm_rows, period, candidates, 2)) for period in periods),
    }


def oracle_row(context: OracleContext) -> dict[str, Any]:
    rows = [context.arm_rows[arm][context.period] for arm in context.candidates if context.period in context.arm_rows.get(arm, {})]
    ranked = sorted(rows, key=lambda row: (-row.row["best_hits"], -row.row["net"], row.arm))
    chosen = tuple(row.arm for row in ranked[: context.budget])
    tickets = merge_tickets(context.arm_rows, context.period, chosen)
    actual = actual_for_period(context.arm_rows, context.period)
    return {"period": context.period, "arms": chosen, **evaluate_xuan5(tickets, actual)}


def forward_rows(
    current: Mapping[str, s104.Event],
    historical: Mapping[str, Sequence[s104.Event]],
    policies: Sequence[Policy],
) -> dict[str, Any]:
    arm_rows = build_arm_rows(historical, 240)
    append_current_rows(arm_rows, current, historical)
    periods = tuple(sorted({period for rows in arm_rows.values() for period in rows}, key=int))
    selected = ("static::data_line::base", "static::data_line::pm3", "router_no_top_w60_b1", "router_no_top_w60_b2")
    out = {}
    for policy in policies:
        if policy.name not in selected or not periods:
            continue
        rows = evaluate_policy(EvalContext(policy, arm_rows, periods))
        out[policy.name] = {"evaluation": rows[-1] if rows else {}}
    return out


def append_current_rows(
    arm_rows: dict[str, dict[str, ArmRow]],
    current: Mapping[str, s104.Event],
    historical: Mapping[str, Sequence[s104.Event]],
) -> None:
    source_lookup = {name: event for name, event in current.items()}
    for source, event in current.items():
        past = tuple(historical.get(source, ()))[-60:]
        for variant in VARIANTS:
            arm = f"{source}::{variant}"
            tickets = tickets_for_variant(TicketContext(event, variant, past, source_lookup))
            arm_rows.setdefault(arm, {})[event.period] = ArmRow(
                event.period,
                arm,
                source,
                variant,
                tickets,
                event.actual,
                evaluate_xuan5(tickets, event.actual),
            )


def payload_for(context: PayloadContext) -> dict[str, Any]:
    metrics = {name: summarize(rows, name) for name, rows in context.policy_rows.items()}
    oracle = {name: summarize(rows, name) for name, rows in context.oracle_rows.items()}
    return {
        "stage": "stage107_xuan5_micro_adjust",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(context.config),
        "eval_range": f"{context.periods[0]}-{context.periods[-1]}",
        "policy_metrics": metrics,
        "oracle_metrics": oracle,
        "top_policies": top_rows(metrics),
        "oracle_rows": top_rows(oracle),
        "block_audit": {name: block_rows(rows) for name, rows in {**context.policy_rows, **context.oracle_rows}.items()},
        "forward": context.forward,
        "verdict": verdict(metrics, oracle),
    }


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "config_path": str(config.config_path),
        "output_dir": str(config.output_dir),
        "eval_periods": config.eval_periods,
        "extra_actual_period": config.extra_actual_period,
        "extra_actual_numbers": list(config.extra_actual_numbers),
        "sources": list(SOURCE_NAMES),
        "variants": list(VARIANTS),
    }


def summarize(rows: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    stake = np.asarray([float(row["stake"]) for row in rows], dtype=np.float64)
    net = np.asarray([float(row["net"]) for row in rows], dtype=np.float64)
    no_top = np.asarray([float(row["net_no_top"]) for row in rows], dtype=np.float64)
    hits = np.asarray([float(row["best_hits"]) for row in rows], dtype=np.float64)
    total_stake = float(stake.sum())
    return {
        "name": name,
        "periods": len(rows),
        "bet_periods": int(np.sum(stake > 0)),
        "total_stake": round(total_stake, 4),
        "total_net": round(float(net.sum()), 4),
        "roi": round(float(net.sum() / total_stake), 6) if total_stake else 0.0,
        "total_net_no_top": round(float(no_top.sum()), 4),
        "no_top_roi": round(float(no_top.sum() / total_stake), 6) if total_stake else 0.0,
        "avg_tickets": round(float(np.mean([row["ticket_count"] for row in rows])), 6) if rows else 0.0,
        "ge3_periods": int(np.sum(hits >= 3)),
        "ge4_periods": int(np.sum(hits >= 4)),
        "ge5_periods": int(np.sum(hits >= 5)),
        "max_drawdown": round(float(s104.max_drawdown(no_top)), 4),
        "best_period_net": round(float(net.max(initial=0.0)), 4),
    }


def top_rows(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(row) for row in sorted(metrics.values(), key=lambda row: (-row["no_top_roi"], -row["total_net_no_top"], row["name"]))[:20]]


def block_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    blocks = []
    for start in range(0, len(rows), BLOCK_SIZE):
        chunk = rows[start : start + BLOCK_SIZE]
        block = summarize(chunk, "block")
        block.update({"block": len(blocks) + 1, "first_period": chunk[0]["period"], "last_period": chunk[-1]["period"]})
        blocks.append(block)
    return blocks


def verdict(metrics: Mapping[str, Mapping[str, Any]], oracle: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best = max(metrics.values(), key=lambda row: (row["no_top_roi"], row["total_net_no_top"]))
    best_oracle = max(oracle.values(), key=lambda row: (row["no_top_roi"], row["total_net_no_top"]))
    return {
        "production_allowed": False,
        "best_policy": best["name"],
        "best_policy_no_top_roi": best["no_top_roi"],
        "best_oracle": best_oracle["name"],
        "best_oracle_no_top_roi": best_oracle["no_top_roi"],
        "block_policy_names": block_names(best["name"], best_oracle["name"]),
        "recommendation": recommendation(best, best_oracle),
        "notes": [
            "oracle rows are non-causal upper bounds and cannot be used for betting",
            f"best causal avg_tickets={best['avg_tickets']}",
        ],
    }


def block_names(best: str, oracle: str) -> tuple[str, ...]:
    names = ["static::data_line::base", "static::data_line::pm3", best, oracle]
    return tuple(dict.fromkeys(names))


def recommendation(best: Mapping[str, Any], oracle: Mapping[str, Any]) -> str:
    if float(best["no_top_roi"]) > 0:
        return "a causal xuan5 micro-adjustment slice is positive; keep shadow until null and future lock confirm it"
    if float(oracle["no_top_roi"]) > 0:
        return "micro candidates contain value only under oracle selection; source/offset selection is still the bottleneck"
    return "xuan5 micro-adjustment did not overcome cost after causal routing"


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage107_xuan5_micro_adjust_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage107_xuan5_micro_adjust_summary.md").write_text(markdown(payload), encoding="utf-8")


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
    parser.add_argument("--eval-periods", type=int, default=240)
    parser.add_argument("--extra-actual", default="")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    period, numbers = parse_extra_actual(args.extra_actual)
    return Config(args.config, args.output_dir, int(args.eval_periods), period, numbers)


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
