"""Stage110 - fallback router when the Stage106 buy gate is closed."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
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

from experiments.stage105_selective_neighbor_router import run as s105
from experiments.stage106_neighbor_router_gates import run as s106
from experiments.stage108_xuan5_budget_distance import run as s108
from experiments.stage109_purchase_strategy_synthesis import run as s109
from experiments.stage110_gate_closed_fallback.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v150_stage110_gate_closed_fallback_20260602"
EVAL_PERIODS = 240
BUILD_PERIODS = 840
RECENT_PERIODS = 10
SOURCE_NAMES = ("data_line", "fusion_line", "residual_attention_line", "rrf_fusion_residual_ml")
MAINLINE_PLAYS = ("xuan3", "xuan4", "xuan5", "xuan7", "xuan8")
XUAN5_MODES = ("one_swap5", "two_swap5", "distance5", "halo6")


@dataclass(frozen=True)
class Config:
    config_path: Path = ROOT / "config" / "keno8.yaml"
    output_dir: Path = DEFAULT_OUTPUT
    extra_actual_period: str | None = None
    extra_actual_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class ArmRow:
    period: str
    arm: str
    family: str
    tickets: Mapping[str, tuple[tuple[int, ...], ...]]
    actual: frozenset[int]
    row: Mapping[str, float]


@dataclass(frozen=True)
class Policy:
    name: str
    families: tuple[str, ...]
    window: int
    threshold: float
    max_stake: float
    force: bool = False
    min_history: int = 20


@dataclass(frozen=True)
class EvalContext:
    policy: Policy
    arm_rows: Mapping[str, Mapping[str, ArmRow]]
    gate: s109.GateInputs
    periods: tuple[str, ...]


@dataclass(frozen=True)
class ChooseContext:
    policy: Policy
    arm_rows: Mapping[str, Mapping[str, ArmRow]]
    period: str
    past_periods: tuple[str, ...]


@dataclass(frozen=True)
class RuntimeContext:
    config: Config
    runtime: s109.RuntimeInputs
    gate: s109.GateInputs
    arm_rows: Mapping[str, Mapping[str, ArmRow]]
    current_arms: Mapping[str, ArmRow]
    periods: tuple[str, ...]


def run(config: Config) -> dict[str, Any]:
    runtime = s109.build_runtime_inputs(stage109_config(config))
    gate = s109.build_gate_inputs(runtime)
    arm_rows = build_arm_rows(runtime)
    current_arms = build_current_arms(runtime)
    periods = tuple(sorted({period for rows in arm_rows.values() for period in rows}, key=int)[-EVAL_PERIODS:])
    context = RuntimeContext(config, runtime, gate, arm_rows, current_arms, periods)
    payload = payload_for(context)
    write_outputs(payload, config.output_dir)
    return payload


def stage109_config(config: Config) -> s109.Config:
    return s109.Config(
        config_path=config.config_path,
        extra_actual_period=config.extra_actual_period,
        extra_actual_numbers=config.extra_actual_numbers,
    )


def build_arm_rows(runtime: s109.RuntimeInputs) -> dict[str, dict[str, ArmRow]]:
    by_period = s105.period_sources(runtime.historical)
    out: dict[str, dict[str, ArmRow]] = {}
    for source in SOURCE_NAMES:
        events = tuple(sorted(runtime.historical.get(source, ()), key=lambda row: int(row.period))[-BUILD_PERIODS:])
        out.update(mainline_rows(source, events, by_period))
        out.update(xuan5_rows(source, events, by_period))
    return out


def mainline_rows(
    source: str,
    events: Sequence[s105.s104.Event],
    by_period: Mapping[str, Mapping[str, s105.s104.Event]],
) -> dict[str, dict[str, ArmRow]]:
    out = {}
    for play in MAINLINE_PLAYS:
        family = f"mainline_{play}"
        arm = f"{source}::{family}"
        out[arm] = {}
        for event in events:
            tickets = s105.mainline_tickets(event, by_period.get(event.period, {}), f"consensus1_{play}")
            out[arm][event.period] = arm_row(event, arm, family, tickets)
    return out


def xuan5_rows(
    source: str,
    events: Sequence[s108.s104.Event],
    by_period: Mapping[str, Mapping[str, s108.s104.Event]],
) -> dict[str, dict[str, ArmRow]]:
    out = {}
    for mode in XUAN5_MODES:
        family = f"xuan5_{mode}"
        arm = f"{source}::{family}"
        out[arm] = {}
        for index, event in enumerate(events):
            lookup = by_period.get(event.period, {})
            context = s108.TicketContext(event, lookup, tuple(events[max(0, index - 60) : index]), mode)
            tickets = {"xuan5": s108.tickets_for_mode(context)}
            out[arm][event.period] = arm_row(event, arm, family, tickets)
    return out


def arm_row(
    event: s108.s104.Event,
    arm: str,
    family: str,
    tickets: Mapping[str, Sequence[Sequence[int]]],
) -> ArmRow:
    grouped = {play: tuple(tuple(ticket) for ticket in values) for play, values in tickets.items()}
    return ArmRow(event.period, arm, family, grouped, event.actual, s105.evaluate_grouped(grouped, event.actual))


def build_current_arms(runtime: s109.RuntimeInputs) -> dict[str, ArmRow]:
    by_period = {event.period: runtime.current for event in runtime.current.values()}
    out: dict[str, ArmRow] = {}
    for source in SOURCE_NAMES:
        if source not in runtime.current:
            continue
        event = runtime.current[source]
        out.update(current_mainline_rows(source, event, by_period))
        out.update(current_xuan5_rows(source, event, runtime))
    return out


def current_mainline_rows(
    source: str,
    event: s108.s104.Event,
    by_period: Mapping[str, Mapping[str, s108.s104.Event]],
) -> dict[str, ArmRow]:
    out = {}
    for play in MAINLINE_PLAYS:
        family = f"mainline_{play}"
        arm = f"{source}::{family}"
        tickets = s105.mainline_tickets(event, by_period.get(event.period, {}), f"consensus1_{play}")
        out[arm] = arm_row(event, arm, family, tickets)
    return out


def current_xuan5_rows(source: str, event: s108.s104.Event, runtime: s109.RuntimeInputs) -> dict[str, ArmRow]:
    events = tuple(sorted(runtime.historical.get(source, ()), key=lambda row: int(row.period))[-60:])
    out = {}
    for mode in XUAN5_MODES:
        family = f"xuan5_{mode}"
        arm = f"{source}::{family}"
        tickets = {"xuan5": s108.tickets_for_mode(s108.TicketContext(event, runtime.current, events, mode))}
        out[arm] = arm_row(event, arm, family, tickets)
    return out


def policy_specs() -> tuple[Policy, ...]:
    return (
        Policy("closed_forced_any_w60_10", all_families(), 60, -999.0, 10.0, True),
        Policy("closed_gate_any_w60_t0_10", all_families(), 60, 0.0, 10.0),
        Policy("closed_gate_any_w60_tneg10_10", all_families(), 60, -0.10, 10.0),
        Policy("closed_forced_xuan3_4_w60_10", ("mainline_xuan3", "mainline_xuan4"), 60, -999.0, 10.0, True),
        Policy("closed_gate_xuan3_4_w60_t0_10", ("mainline_xuan3", "mainline_xuan4"), 60, 0.0, 10.0),
        Policy("closed_forced_xuan5_adjust_w60_10", xuan5_families(), 60, -999.0, 10.0, True),
        Policy("closed_gate_xuan5_adjust_w60_t0_10", xuan5_families(), 60, 0.0, 10.0),
        Policy("closed_gate_any_w60_t0_12", all_families(), 60, 0.0, 12.0),
    )


def all_families() -> tuple[str, ...]:
    return tuple(f"mainline_{play}" for play in MAINLINE_PLAYS) + xuan5_families()


def xuan5_families() -> tuple[str, ...]:
    return tuple(f"xuan5_{mode}" for mode in XUAN5_MODES)


def payload_for(context: RuntimeContext) -> dict[str, Any]:
    policies = policy_specs()
    rows_by_policy = {policy.name: evaluate_policy(EvalContext(policy, context.arm_rows, context.gate, context.periods)) for policy in policies}
    metrics = tuple(summarize(name, rows) for name, rows in rows_by_policy.items())
    current = current_payload(context, policies)
    recent = recent_payload(context, rows_by_policy)
    return {
        "stage": "stage110_gate_closed_fallback",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(context.config),
        "policy_metrics": metrics,
        "current": current,
        "recent_10": recent,
        "verdict": verdict(metrics, current),
    }


def evaluate_policy(context: EvalContext) -> tuple[dict[str, Any], ...]:
    rows = []
    for period in context.periods:
        gate_row = s109.gate_snapshot(period, context.gate)
        if gate_row["action"] != "skip":
            continue
        past = tuple(item for item in context.periods if int(item) < int(period))
        chosen = choose_arms(ChooseContext(context.policy, context.arm_rows, period, past))
        rows.append(evaluate_chosen(period, chosen, context.arm_rows, context.policy.name))
    return tuple(rows)


def choose_arms(context: ChooseContext) -> tuple[str, ...]:
    candidates = scored_candidates(context)
    if not candidates:
        return ()
    selected: list[str] = []
    used_stake = 0.0
    for arm, score, stake in candidates:
        if not context.policy.force and score < context.policy.threshold:
            continue
        if used_stake + stake > context.policy.max_stake:
            continue
        selected.append(arm)
        used_stake += stake
        break
    return tuple(selected)


def scored_candidates(context: ChooseContext) -> list[tuple[str, float, float]]:
    out = []
    for arm, rows in context.arm_rows.items():
        row = rows.get(context.period)
        if row is None or row.family not in context.policy.families:
            continue
        score = rolling_score(rows, context.past_periods[-context.policy.window :], context.policy.min_history)
        out.append((arm, score, float(row.row["stake"])))
    return sorted(out, key=lambda item: (-item[1], item[0]))


def rolling_score(rows: Mapping[str, ArmRow], periods: Sequence[str], min_history: int) -> float:
    selected = [rows[period].row for period in periods if period in rows and rows[period].row["stake"] > 0]
    if len(selected) < min_history:
        return -999.0
    stake = sum(float(row["stake"]) for row in selected)
    no_top = sum(float(row["net_no_top"]) for row in selected)
    drawdown = s105.max_drawdown([float(row["net_no_top"]) for row in selected])
    return float(no_top / stake) - 0.10 * float(drawdown / stake)


def evaluate_chosen(
    period: str,
    chosen: Sequence[str],
    arm_rows: Mapping[str, Mapping[str, ArmRow]],
    policy_name: str,
) -> dict[str, Any]:
    groups = [arm_rows[arm][period].tickets for arm in chosen]
    tickets = s105.merge_tickets(groups)
    actual = actual_for_period(arm_rows, period)
    return {
        "period": period,
        "policy": policy_name,
        "selected_arms": list(chosen),
        "tickets": ticket_details(chosen, arm_rows, period),
        "reason": "selected by fallback router" if chosen else "no fallback arm passed score/stake constraints",
        **s105.evaluate_grouped(tickets, actual),
    }


def actual_for_period(arm_rows: Mapping[str, Mapping[str, ArmRow]], period: str) -> frozenset[int]:
    for rows in arm_rows.values():
        if period in rows:
            return rows[period].actual
    raise ValueError(f"missing actual for period {period}")


def summarize(name: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    stake = np.asarray([float(row["stake"]) for row in rows], dtype=np.float64)
    net = np.asarray([float(row["net"]) for row in rows], dtype=np.float64)
    no_top = np.asarray([float(row["net_no_top"]) for row in rows], dtype=np.float64)
    hits = np.asarray([float(row["best_hits"]) for row in rows], dtype=np.float64)
    total_stake = float(stake.sum())
    return {
        "name": name,
        "periods": len(rows),
        "bet_periods": int(np.sum(stake > 0)),
        "skipped_periods": int(np.sum(stake <= 0)),
        "total_stake": round(total_stake, 4),
        "total_net": round(float(net.sum()), 4),
        "roi": round(float(net.sum() / total_stake), 6) if total_stake else 0.0,
        "total_net_no_top": round(float(no_top.sum()), 4),
        "no_top_roi": round(float(no_top.sum() / total_stake), 6) if total_stake else 0.0,
        "avg_best_hits": round(float(hits.mean()), 6) if len(hits) else 0.0,
        "ge3_periods": int(np.sum(hits >= 3)),
        "ge4_periods": int(np.sum(hits >= 4)),
        "ge5_periods": int(np.sum(hits >= 5)),
        "max_drawdown": round(float(s105.max_drawdown(net)), 4),
    }


def current_payload(context: RuntimeContext, policies: Sequence[Policy]) -> dict[str, Any]:
    if not context.current_arms:
        return {}
    current_periods = {row.period for row in context.current_arms.values()}
    if len(current_periods) != 1:
        raise ValueError(f"current arms span multiple periods: {sorted(current_periods)}")
    period = context.config.extra_actual_period or next(iter(current_periods))
    gate_row = s109.gate_snapshot(period, context.gate)
    rows = []
    arm_rows = merge_current_arm_rows(context.arm_rows, context.current_arms, period)
    past = context.periods
    actual_available = bool(actual_for_period(arm_rows, period))
    for policy in policies:
        chosen = choose_arms(ChooseContext(policy, arm_rows, period, past))
        evaluated = evaluate_chosen(period, chosen, arm_rows, policy.name)
        rows.append(current_policy_row(policy.name, chosen, evaluated, arm_rows, period))
    return {
        "period": period,
        "actual_available": actual_available,
        "gate_action": gate_row["action"],
        "policy_rows": rows,
    }


def merge_current_arm_rows(
    historical: Mapping[str, Mapping[str, ArmRow]],
    current: Mapping[str, ArmRow],
    period: str,
) -> dict[str, dict[str, ArmRow]]:
    out = {arm: dict(rows) for arm, rows in historical.items()}
    for arm, row in current.items():
        out.setdefault(arm, {})[period] = row
    return out


def current_policy_row(
    name: str,
    chosen: Sequence[str],
    evaluated: Mapping[str, Any],
    arm_rows: Mapping[str, Mapping[str, ArmRow]],
    period: str,
) -> dict[str, Any]:
    tickets = ticket_details(chosen, arm_rows, period)
    actual_available = bool(actual_for_period(arm_rows, period))
    action = "buy" if float(evaluated.get("stake") or 0.0) > 0 else "skip"
    result = {
        key: evaluated.get(key)
        for key in ("stake", "gross", "net", "net_no_top", "best_hits", "ticket_count")
    }
    if not actual_available:
        result.update({"gross": None, "net": None, "net_no_top": None, "best_hits": None})
    return {
        "policy": name,
        "action": action,
        "selected_arms": list(chosen),
        "tickets": tickets,
        "actual_available": actual_available,
        "reason": "selected by fallback router" if chosen else "no fallback arm passed score/stake constraints",
        **result,
    }


def recent_payload(
    context: RuntimeContext,
    rows_by_policy: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, Any], ...]:
    recent_periods = context.periods[-RECENT_PERIODS:]
    rows = []
    for period in recent_periods:
        gate_row = s109.gate_snapshot(period, context.gate)
        policy_rows = tuple(row_for_period(rows_by_policy, period))
        rows.append({"period": period, "gate_action": gate_row["action"], "best_policy_row": best_policy_row(policy_rows)})
    return tuple(rows)


def row_for_period(
    rows_by_policy: Mapping[str, Sequence[Mapping[str, Any]]],
    period: str,
) -> list[Mapping[str, Any]]:
    return [row for rows in rows_by_policy.values() for row in rows if row.get("period") == period]


def best_policy_row(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"policy": "none", "reason": "gate open or no closed-period row"}
    best = max(rows, key=lambda row: (float(row.get("net") or 0.0), float(row.get("best_hits") or 0.0)))
    return dict(best)


def ticket_details(
    chosen: Sequence[str],
    arm_rows: Mapping[str, Mapping[str, ArmRow]],
    period: str,
) -> list[dict[str, Any]]:
    details = []
    actual = actual_for_period(arm_rows, period)
    for arm in chosen:
        for play, tickets in arm_rows[arm][period].tickets.items():
            for ticket in tickets:
                hits = sorted(set(ticket) & set(actual))
                details.append(
                    {
                        "arm": arm,
                        "play": play,
                        "numbers": list(ticket),
                        "hit_numbers": hits,
                        "hits": len(hits) if actual else None,
                        "pending": not bool(actual),
                    }
                )
    return details


def verdict(metrics: Sequence[Mapping[str, Any]], current: Mapping[str, Any]) -> dict[str, Any]:
    best = max(metrics, key=lambda row: (float(row.get("total_net_no_top") or 0.0), float(row.get("total_net") or 0.0)))
    return {
        "production_allowed": False,
        "best_policy": best.get("name"),
        "recommendation": recommendation(best, current),
        "reason": "fallback is evaluated only inside Stage106-closed periods; it must pass future lock before replacing skip",
    }


def recommendation(best: Mapping[str, Any], current: Mapping[str, Any]) -> str:
    if float(best.get("total_net") or 0.0) <= 0:
        return "do not replace skip; tested fallback policies are not positive on closed periods"
    current_rows = current.get("policy_rows") or []
    positive_current = [row for row in current_rows if float(row.get("net") or 0.0) > 0]
    if positive_current:
        return "fallback has historical lift and current positive audit, but remains shadow"
    return "fallback has historical lift, but current audit is not positive; keep shadow"


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "config_path": str(config.config_path),
        "output_dir": str(config.output_dir),
        "eval_periods": EVAL_PERIODS,
        "extra_actual_period": config.extra_actual_period,
        "extra_actual_numbers": list(config.extra_actual_numbers),
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage110_gate_closed_fallback_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage110_gate_closed_fallback_summary.md").write_text(markdown(payload), encoding="utf-8")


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
    parser.add_argument("--extra-actual", default="")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    period, numbers = parse_extra_actual(args.extra_actual)
    return Config(args.config, args.output_dir, period, numbers)


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
