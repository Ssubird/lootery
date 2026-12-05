"""Stage109 - synthesis of buy/no-buy gates and xuan5 budget tickets."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments.stage105_selective_neighbor_router import run as s105
from experiments.stage106_neighbor_router_gates import run as s106
from experiments.stage108_xuan5_budget_distance import run as s108
from experiments.stage109_purchase_strategy_synthesis.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v149_stage109_purchase_strategy_synthesis_20260602"
GATE_ARM = "data_halo7_c1"
GATE_POLICY = "gate_data7_w60_s8_l3"
BASELINE_POLICY = "static_data_halo7_c1"
PRIMARY_STRATEGY = "data_line::two_swap5"
OPTIONAL_STRATEGY = "data_line::halo6"
RECENT_WINDOW = 240
LONG_WINDOW = 720
GATE_HISTORY = 840


@dataclass(frozen=True)
class Config:
    config_path: Path = ROOT / "config" / "keno8.yaml"
    output_dir: Path = DEFAULT_OUTPUT
    recent_periods: int = 10
    extra_actual_period: str | None = None
    extra_actual_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class GateInputs:
    policy: s106.Policy
    arm_rows: Mapping[str, Mapping[str, s105.ArmRow]]
    all_periods: tuple[str, ...]
    current_arms: Mapping[str, Any]


@dataclass(frozen=True)
class RuntimeInputs:
    historical: Mapping[str, tuple[s108.s104.Event, ...]]
    current: Mapping[str, s108.s104.Event]


@dataclass(frozen=True)
class BudgetInputs:
    historical: Mapping[str, tuple[s108.s104.Event, ...]]
    current: Mapping[str, s108.s104.Event]
    lookup: Mapping[str, Mapping[str, s108.s104.Event]]


@dataclass(frozen=True)
class PeriodContext:
    event: s108.s104.Event
    source_lookup: Mapping[str, s108.s104.Event]
    past_events: tuple[s108.s104.Event, ...]


@dataclass(frozen=True)
class ReportContext:
    config: Config
    gate: GateInputs
    budget: BudgetInputs
    recent_rows: tuple[dict[str, Any], ...]
    gate_metrics: tuple[dict[str, Any], ...]
    budget_metrics: tuple[dict[str, Any], ...]


def run(config: Config) -> dict[str, Any]:
    runtime = build_runtime_inputs(config)
    gate = build_gate_inputs(runtime)
    budget = build_budget_inputs(runtime)
    recent_contexts = recent_period_contexts(config, budget)
    recent_rows = tuple(period_row(context, gate) for context in recent_contexts)
    report_context = ReportContext(
        config,
        gate,
        budget,
        recent_rows,
        gate_metric_rows(gate),
        budget_metric_rows(budget),
    )
    payload = payload_for(report_context)
    write_outputs(payload, config.output_dir)
    return payload


def build_runtime_inputs(config: Config) -> RuntimeInputs:
    app_config = s105.load_config(config.config_path)
    source_set = s105.build_runtime_source_set(app_config)
    historical = s105.s104.build_event_panel(source_set.historical)
    current = s105.s104.build_current_panel(source_set.current, stage104_config(config))
    return RuntimeInputs(historical, current)


def build_gate_inputs(runtime: RuntimeInputs) -> GateInputs:
    by_period = s105.period_sources(runtime.historical)
    rows = s105.mainline_arm_rows(
        runtime.historical.get("data_line", ()),
        by_period,
        GATE_ARM,
        "consensus1_xuan7",
        GATE_HISTORY,
    )
    current_arms = current_gate_arms(runtime.current)
    all_periods = tuple(sorted(rows, key=int))
    policy = s106.gated_policy(s106.GateSpec(GATE_POLICY, (GATE_ARM,), 60, 8, 3))
    return GateInputs(policy, {GATE_ARM: rows}, all_periods, current_arms)


def stage104_config(config: Config) -> s105.s104.Stage104Config:
    return s105.s104.Stage104Config(
        config_path=config.config_path,
        extra_actual_period=config.extra_actual_period,
        extra_actual_numbers=config.extra_actual_numbers,
    )


def current_gate_arms(current: Mapping[str, s105.s104.Event]) -> dict[str, Any]:
    if "data_line" not in current:
        return {}
    by_period = {event.period: current for event in current.values()}
    event = current["data_line"]
    tickets = s105.mainline_tickets(event, by_period.get(event.period, {}), "consensus1_xuan7")
    return {GATE_ARM: s105.current_payload(tickets, event.actual)}


def build_budget_inputs(runtime: RuntimeInputs) -> BudgetInputs:
    historical = {name: tuple(runtime.historical.get(name, ())) for name in s108.SOURCE_NAMES}
    current = {name: runtime.current[name] for name in s108.SOURCE_NAMES if name in runtime.current}
    lookup = s108.period_lookup(historical)
    return BudgetInputs(historical, current, lookup)


def recent_period_contexts(config: Config, budget: BudgetInputs) -> tuple[PeriodContext, ...]:
    events = list(sorted(budget.historical.get("data_line", ()), key=lambda row: int(row.period)))
    events = append_current_event(config, budget, events)
    scoped = events[-config.recent_periods :]
    return tuple(period_context(event, budget, tuple(events)) for event in scoped)


def append_current_event(
    config: Config,
    budget: BudgetInputs,
    events: list[s108.s104.Event],
) -> list[s108.s104.Event]:
    if "data_line" not in budget.current:
        return events
    current_event = budget.current["data_line"]
    target_period = config.extra_actual_period or current_event.period
    if any(event.period == target_period for event in events):
        return events
    if current_event.period != target_period:
        raise ValueError(f"current period {current_event.period} != target {target_period}")
    return [*events, current_event]


def period_context(
    event: s108.s104.Event,
    budget: BudgetInputs,
    all_events: tuple[s108.s104.Event, ...],
) -> PeriodContext:
    lookup = budget.lookup.get(event.period)
    if lookup is None:
        lookup = budget.current if event.period in {row.period for row in budget.current.values()} else {}
    past = tuple(row for row in all_events if int(row.period) < int(event.period))
    return PeriodContext(event, lookup, past)


def period_row(context: PeriodContext, gate: GateInputs) -> dict[str, Any]:
    gate_row = gate_snapshot(context.event.period, gate)
    primary = strategy_payload(context, "two_swap5", PRIMARY_STRATEGY)
    optional = strategy_payload(context, "halo6", OPTIONAL_STRATEGY)
    actual_available = bool(context.event.actual)
    executed = primary["evaluation"] if gate_row["action"] == "buy" and actual_available else empty_execution()
    return {
        "period": context.event.period,
        "actual": sorted(context.event.actual),
        "actual_available": actual_available,
        "action": gate_row["action"],
        "reason": gate_row["reason"],
        "gate": gate_row,
        "primary": primary,
        "optional": optional,
        "executed": executed,
    }


def gate_snapshot(period: str, gate: GateInputs) -> dict[str, Any]:
    past_periods = past_gate_periods(period, gate)
    available = available_gate_arms(period, gate)
    context = s106.ChooseContext(gate.policy, gate.arm_rows, period, past_periods, available)
    chosen = s106.choose_arms(context)
    diagnostics = gate_diagnostics(context, GATE_ARM)
    action = "buy" if chosen else "skip"
    return {
        "policy": gate.policy.name,
        "arm": GATE_ARM,
        "action": action,
        "chosen_arms": list(chosen),
        "checks": diagnostics,
        "reason": gate_reason(action, diagnostics),
    }


def past_gate_periods(period: str, gate: GateInputs) -> tuple[str, ...]:
    if period not in gate.all_periods:
        return gate.all_periods
    index = gate.all_periods.index(period)
    return gate.all_periods[:index]


def available_gate_arms(period: str, gate: GateInputs) -> tuple[str, ...]:
    if period not in gate.all_periods:
        return tuple(gate.current_arms)
    return tuple(arm for arm, rows in gate.arm_rows.items() if period in rows)


def gate_diagnostics(context: s106.ChooseContext, arm: str) -> dict[str, Any]:
    long_rows = s106.window_rows(context, arm, context.policy.long_window)
    short_rows = s106.window_rows(context, arm, context.policy.short_window)
    long_score = s106.arm_score(context, arm)
    short_score = s106.short_score(context, arm)
    streak = s106.loss_streak(context, arm)
    drawdown = s106.recent_drawdown(context, arm)
    failures = gate_failures(context, long_rows, long_score, short_score, streak, drawdown)
    return {
        "long_count": len(long_rows),
        "short_count": len(short_rows),
        "long_score": round(float(long_score), 6),
        "short_score": round(float(short_score), 6),
        "loss_streak": int(streak),
        "recent_drawdown": round(float(drawdown), 4),
        "failures": failures,
    }


def gate_failures(
    context: s106.ChooseContext,
    long_rows: Sequence[Mapping[str, float]],
    long_score: float,
    short_score: float,
    streak: int,
    drawdown: float,
) -> list[str]:
    failures: list[str] = []
    policy = context.policy
    if GATE_ARM not in context.available_arms:
        failures.append("候选臂当期不可用")
    if len(long_rows) < policy.min_history:
        failures.append(f"长窗历史不足 {len(long_rows)} < {policy.min_history}")
    if long_score < policy.min_long_score:
        failures.append(f"长窗评分 {long_score:.3f} < {policy.min_long_score:.1f}")
    if short_score < policy.min_short_score:
        failures.append(f"短窗评分 {short_score:.3f} < {policy.min_short_score:.1f}")
    if streak >= policy.max_loss_streak:
        failures.append(f"连续亏损 {streak} >= {policy.max_loss_streak}")
    if drawdown > policy.max_short_drawdown:
        failures.append(f"短窗回撤 {drawdown:.0f} > {policy.max_short_drawdown:.0f}")
    return failures


def gate_reason(action: str, diagnostics: Mapping[str, Any]) -> str:
    failures = diagnostics.get("failures") or []
    if action == "buy":
        return "Stage106 gate 打开：长窗、短窗、连续亏损和短窗回撤检查均通过"
    return "Stage106 gate 关闭：" + "；".join(str(item) for item in failures)


def strategy_payload(context: PeriodContext, mode: str, name: str) -> dict[str, Any]:
    ticket_context = s108.TicketContext(context.event, context.source_lookup, context.past_events[-60:], mode)
    tickets = s108.tickets_for_mode(ticket_context)
    return {
        "strategy": name,
        "tickets": [list(ticket) for ticket in tickets],
        "ticket_hits": ticket_hit_rows(tickets, context.event.actual),
        "evaluation": (
            s108.evaluate_xuan5(tickets, context.event.actual)
            if context.event.actual
            else pending_xuan5_evaluation(tickets)
        ),
    }


def ticket_hit_rows(tickets: Sequence[Sequence[int]], actual: frozenset[int]) -> list[dict[str, Any]]:
    rows = []
    actual_set = set(actual)
    for ticket in tickets:
        numbers = tuple(int(number) for number in ticket)
        hits = sorted(set(numbers) & actual_set)
        rows.append(
            {
                "numbers": list(numbers),
                "hits": len(hits) if actual else None,
                "hit_numbers": hits,
                "pending": not bool(actual),
            }
        )
    return rows


def empty_execution() -> dict[str, float]:
    return {"stake": 0.0, "gross": 0.0, "net": 0.0, "best_hits": 0.0, "hit5": 0.0, "ticket_count": 0.0}


def pending_xuan5_evaluation(tickets: Sequence[Sequence[int]]) -> dict[str, Any]:
    return {
        "stake": float(len(tickets) * 2),
        "gross": None,
        "net": None,
        "best_hits": None,
        "hit5": None,
        "ticket_count": float(len(tickets)),
        "pending": True,
    }


def gate_metric_rows(gate: GateInputs) -> tuple[dict[str, Any], ...]:
    periods = gate.all_periods[-RECENT_WINDOW:]
    policies = (
        s106.static_policy(BASELINE_POLICY, (GATE_ARM,)),
        gate.policy,
    )
    rows = []
    for policy in policies:
        evaluated = s106.evaluate_policy(s106.EvalContext(policy, gate.arm_rows, gate.all_periods, periods))
        rows.append(dict(s106.summarize(evaluated, policy.name)))
    return tuple(rows)


def budget_metric_rows(budget: BudgetInputs) -> tuple[dict[str, Any], ...]:
    strategies = (
        s108.Strategy(PRIMARY_STRATEGY, "data_line", "two_swap5"),
        s108.Strategy(OPTIONAL_STRATEGY, "data_line", "halo6"),
    )
    long_rows = s108.evaluate_strategies(budget.historical, strategies, LONG_WINDOW)
    recent_rows = s108.trim_rows(long_rows, RECENT_WINDOW)
    return tuple(metric_rows_for_window(recent_rows, "recent240") + metric_rows_for_window(long_rows, "long720"))


def metric_rows_for_window(
    rows_by_strategy: Mapping[str, Sequence[Mapping[str, Any]]],
    label: str,
) -> list[dict[str, Any]]:
    metrics = s108.summarize_all(rows_by_strategy)
    rows = []
    for name in (PRIMARY_STRATEGY, OPTIONAL_STRATEGY):
        row = dict(metrics[name])
        row["window"] = label
        rows.append(row)
    return rows


def payload_for(context: ReportContext) -> dict[str, Any]:
    current = context.recent_rows[-1] if context.recent_rows else {}
    return {
        "stage": "stage109_purchase_strategy_synthesis",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(context.config),
        "current": current_decision(current),
        "gate_model": gate_model_payload(context),
        "micro_model": latest_stage107_snapshot(),
        "budget_model": budget_model_payload(context),
        "recent_10": context.recent_rows,
        "recent_executed_summary": summarize_recent_execution(context.recent_rows),
        "verdict": verdict(context),
    }


def current_decision(row: Mapping[str, Any]) -> dict[str, Any]:
    primary = row.get("primary") or {}
    optional = row.get("optional") or {}
    return {
        "period": row.get("period"),
        "actual_available": row.get("actual_available", False),
        "action": row.get("action"),
        "reason": row.get("reason"),
        "primary_strategy": primary.get("strategy"),
        "optional_strategy": optional.get("strategy"),
        "primary_tickets": primary.get("tickets") or [],
        "optional_tickets": optional.get("tickets") or [],
        "primary_evaluation": primary.get("evaluation") or {},
        "optional_evaluation": optional.get("evaluation") or {},
    }


def gate_model_payload(context: ReportContext) -> dict[str, Any]:
    return {
        "policy": GATE_POLICY,
        "arm": GATE_ARM,
        "metrics": context.gate_metrics,
        "description": "60期长窗 + 8期短窗 + 连亏止损 + 短窗回撤的买/不买门控",
    }


def budget_model_payload(context: ReportContext) -> dict[str, Any]:
    return {
        "primary": PRIMARY_STRATEGY,
        "optional": OPTIONAL_STRATEGY,
        "random_baseline": s108.random_baseline(),
        "selected_metrics": context.budget_metrics,
    }


def summarize_recent_execution(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    executed = [row.get("executed") or {} for row in rows]
    stake = sum(float(row.get("stake") or 0.0) for row in executed)
    net = sum(float(row.get("net") or 0.0) for row in executed)
    bought = sum(1 for row in rows if row.get("action") == "buy")
    return {
        "periods": len(rows),
        "executed_periods": bought,
        "skipped_periods": len(rows) - bought,
        "stake": round(stake, 4),
        "net": round(net, 4),
        "roi": round(float(net / stake), 6) if stake else 0.0,
    }


def latest_stage107_snapshot() -> dict[str, Any]:
    path = latest_report_path("v*_stage107_xuan5_micro_adjust_240_*", "stage107_xuan5_micro_adjust_report.json")
    if path is None:
        return {"exists": False}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "exists": True,
        "report_path": relative(path),
        "top_policies": (payload.get("top_policies") or [])[:3],
        "verdict": payload.get("verdict") or {},
    }


def verdict(context: ReportContext) -> dict[str, Any]:
    current = context.recent_rows[-1] if context.recent_rows else {}
    gate_open = current.get("action") == "buy"
    recommendation = current_recommendation(gate_open)
    return {
        "production_allowed": False,
        "current_gate_open": gate_open,
        "recommendation": recommendation,
        "promotion_reason": "Stage106/108 合成后仍需未来锁定验证；当前只能 shadow/paper-trade 展示",
        "primary_when_open": PRIMARY_STRATEGY,
        "optional_when_open": OPTIONAL_STRATEGY,
    }


def current_recommendation(gate_open: bool) -> str:
    if gate_open:
        return f"gate open: execute {PRIMARY_STRATEGY}; optional 12元 uses {OPTIONAL_STRATEGY}"
    return "gate closed: do not buy; show candidate tickets only for audit"


def config_payload(config: Config) -> dict[str, Any]:
    return {
        "config_path": str(config.config_path),
        "output_dir": str(config.output_dir),
        "recent_periods": config.recent_periods,
        "extra_actual_period": config.extra_actual_period,
        "extra_actual_numbers": list(config.extra_actual_numbers),
    }


def latest_report_path(pattern: str, filename: str) -> Path | None:
    paths = sorted((ROOT / "reports" / "experiments").glob(f"{pattern}/{filename}"))
    if not paths:
        return None
    return max(paths, key=lambda path: path.stat().st_mtime)


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage109_purchase_strategy_synthesis_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage109_purchase_strategy_synthesis_summary.md").write_text(markdown(payload), encoding="utf-8")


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
    parser.add_argument("--recent-periods", type=int, default=10)
    parser.add_argument("--extra-actual", default="")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    period, numbers = parse_extra_actual(args.extra_actual)
    return Config(args.config, args.output_dir, int(args.recent_periods), period, numbers)


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "current": payload["current"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
