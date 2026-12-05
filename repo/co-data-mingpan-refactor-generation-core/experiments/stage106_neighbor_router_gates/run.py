"""Stage106 - stop-loss and two-horizon gates for Stage105 neighbor arms."""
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
from experiments.stage106_neighbor_router_gates.reporting import markdown

DEFAULT_OUTPUT = ROOT / "reports" / "experiments" / "v141_stage106_neighbor_router_gates_20260602"
BLOCK_SIZE = 60
BASELINE_POLICY = "static_data_halo7_c1"
DATA_ARMS = ("data_halo3_c1", "data_halo4_c1", "data_halo5_c1", "data_halo7_c1", "data_halo8_c1")
CORE_ARMS = (
    "data_halo3_c1",
    "data_halo4_c1",
    "data_halo5_c1",
    "data_halo7_c1",
    "data_halo8_c1",
    "resid_halo3_c1",
    "resid_halo4_c1",
    "resid_halo5_c1",
    "resid_halo7_c1",
    "resid_halo8_c1",
    "rrf_halo3_c1",
    "rrf_halo4_c1",
    "rrf_halo5_c1",
    "rrf_halo7_c1",
    "rrf_halo8_c1",
    "fusion_halo3_c1",
    "fusion_halo4_c1",
    "fusion_halo5_c1",
    "fusion_halo7_c1",
    "fusion_halo8_c1",
)
FOCUS_FORWARD = (
    "static_data_halo3_c1",
    "static_data_halo7_c1",
    "adaptive_data_w60_s8_l3_b1",
    "adaptive_core_w60_s8_l3_b1",
    "adaptive_core_w60_s12_l3_b2",
    "gate_data3_w60_s8_l3",
    "gate_data7_w60_s8_l3",
)


@dataclass(frozen=True)
class Config:
    config_path: Path = ROOT / "config" / "keno8.yaml"
    output_dir: Path = DEFAULT_OUTPUT
    eval_periods: int = 128
    warmup_periods: int = 120
    extra_actual_period: str | None = None
    extra_actual_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class Policy:
    name: str
    kind: str
    arms: tuple[str, ...]
    long_window: int = 60
    short_window: int = 8
    budget: int = 1
    min_history: int = 20
    min_long_score: float = 0.0
    min_short_score: float = -2.0
    max_loss_streak: int = 99
    max_short_drawdown: float = 999.0


@dataclass(frozen=True)
class ChooseContext:
    policy: Policy
    arm_rows: Mapping[str, Mapping[str, s105.ArmRow]]
    period: str
    past_periods: tuple[str, ...]
    available_arms: tuple[str, ...]


@dataclass(frozen=True)
class AdaptiveSpec:
    name: str
    arms: tuple[str, ...]
    long_window: int
    short_window: int
    budget: int
    max_loss: int


@dataclass(frozen=True)
class GateSpec:
    name: str
    arms: tuple[str, ...]
    long_window: int
    short_window: int
    max_loss: int


@dataclass(frozen=True)
class EvalContext:
    policy: Policy
    arm_rows: Mapping[str, Mapping[str, s105.ArmRow]]
    all_periods: tuple[str, ...]
    eval_periods: tuple[str, ...]


@dataclass(frozen=True)
class PayloadContext:
    config: Config
    rows_by_policy: Mapping[str, Sequence[Mapping[str, Any]]]
    policies: tuple[Policy, ...]
    eval_periods: tuple[str, ...]
    current_arms: Mapping[str, Any]
    arm_rows: Mapping[str, Mapping[str, s105.ArmRow]]
    all_periods: tuple[str, ...]


@dataclass(frozen=True)
class ForwardContext:
    policies: tuple[Policy, ...]
    current_arms: Mapping[str, Any]
    arm_rows: Mapping[str, Mapping[str, s105.ArmRow]]
    all_periods: tuple[str, ...]
    actual: frozenset[int]


def run(config: Config) -> dict[str, Any]:
    build_config = build_stage105_config(config)
    arm_rows = build_arm_rows(build_config)
    all_periods = tuple(sorted({period for rows in arm_rows.values() for period in rows}, key=int))
    eval_periods = tuple(all_periods[-config.eval_periods :])
    policies = policy_specs()
    rows_by_policy = {policy.name: evaluate_policy(EvalContext(policy, arm_rows, all_periods, eval_periods)) for policy in policies}
    current_arms = build_current_arms(build_config)
    payload = payload_for(PayloadContext(config, rows_by_policy, policies, eval_periods, current_arms, arm_rows, all_periods))
    write_outputs(payload, config.output_dir)
    return payload


def build_stage105_config(config: Config) -> s105.Config:
    return s105.Config(
        config_path=config.config_path,
        output_dir=config.output_dir,
        eval_periods=config.eval_periods + config.warmup_periods,
        extra_actual_period=config.extra_actual_period,
        extra_actual_numbers=config.extra_actual_numbers,
    )


def build_arm_rows(config: s105.Config) -> dict[str, dict[str, s105.ArmRow]]:
    sources = s105.build_runtime_source_set(s105.load_config(config.config_path))
    events = s105.s104.build_event_panel(sources.historical)
    return s105.build_all_arm_rows(config, events)


def build_current_arms(config: s105.Config) -> dict[str, Any]:
    sources = s105.build_runtime_source_set(s105.load_config(config.config_path))
    current = s105.s104.build_current_panel(
        sources.current,
        s105.s104.Stage104Config(
            config_path=config.config_path,
            extra_actual_period=config.extra_actual_period,
            extra_actual_numbers=config.extra_actual_numbers,
        ),
    )
    return s105.build_current_arms(current, config)


def policy_specs() -> tuple[Policy, ...]:
    return (
        static_policy("static_data_halo3_c1", ("data_halo3_c1",)),
        static_policy("static_data_halo4_c1", ("data_halo4_c1",)),
        static_policy("static_data_halo5_c1", ("data_halo5_c1",)),
        static_policy("static_data_halo7_c1", ("data_halo7_c1",)),
        static_policy("static_data_halo8_c1", ("data_halo8_c1",)),
        *gated_static_policies(),
        adaptive_policy(AdaptiveSpec("adaptive_data_w60_s8_l3_b1", DATA_ARMS, 60, 8, 1, 3)),
        adaptive_policy(AdaptiveSpec("adaptive_data_w60_s12_l3_b1", DATA_ARMS, 60, 12, 1, 3)),
        adaptive_policy(AdaptiveSpec("adaptive_data_w80_s12_l4_b1", DATA_ARMS, 80, 12, 1, 4)),
        adaptive_policy(AdaptiveSpec("adaptive_core_w60_s8_l3_b1", CORE_ARMS, 60, 8, 1, 3)),
        adaptive_policy(AdaptiveSpec("adaptive_core_w60_s12_l3_b2", CORE_ARMS, 60, 12, 2, 3)),
        adaptive_policy(AdaptiveSpec("adaptive_core_w40_s8_l2_b1", CORE_ARMS, 40, 8, 1, 2)),
        adaptive_policy(AdaptiveSpec("adaptive_core_w80_s16_l4_b2", CORE_ARMS, 80, 16, 2, 4)),
    )


def static_policy(name: str, arms: tuple[str, ...]) -> Policy:
    return Policy(name=name, kind="static", arms=arms, min_history=0, min_long_score=-999.0)


def gated_static_policies() -> tuple[Policy, ...]:
    specs = []
    for arm in ("data_halo3_c1", "data_halo4_c1", "data_halo7_c1", "data_halo8_c1"):
        size = arm.removeprefix("data_halo").removesuffix("_c1")
        specs.append(gated_policy(GateSpec(f"gate_data{size}_w60_s8_l3", (arm,), 60, 8, 3)))
        specs.append(gated_policy(GateSpec(f"gate_data{size}_w80_s12_l4", (arm,), 80, 12, 4)))
    return tuple(specs)


def gated_policy(spec: GateSpec) -> Policy:
    return Policy(
        name=spec.name,
        kind="gated_static",
        arms=spec.arms,
        long_window=spec.long_window,
        short_window=spec.short_window,
        budget=len(spec.arms),
        min_history=20,
        min_long_score=0.0,
        min_short_score=-1.0,
        max_loss_streak=spec.max_loss,
        max_short_drawdown=float(spec.short_window * 2),
    )


def adaptive_policy(spec: AdaptiveSpec) -> Policy:
    return Policy(
        name=spec.name,
        kind="adaptive",
        arms=spec.arms,
        long_window=spec.long_window,
        short_window=spec.short_window,
        budget=spec.budget,
        min_history=20,
        min_long_score=0.0,
        min_short_score=-1.0,
        max_loss_streak=spec.max_loss,
        max_short_drawdown=float(spec.short_window * 2),
    )


def evaluate_policy(context: EvalContext) -> tuple[dict[str, Any], ...]:
    period_index = {period: index for index, period in enumerate(context.all_periods)}
    out = []
    for period in context.eval_periods:
        past = tuple(context.all_periods[: period_index[period]])
        available = tuple(arm for arm, rows in context.arm_rows.items() if period in rows)
        chosen = choose_arms(ChooseContext(context.policy, context.arm_rows, period, past, available))
        tickets = s105.merge_tickets([context.arm_rows[arm][period].tickets for arm in chosen])
        actual = s105.actual_for_period(context.arm_rows, period)
        out.append({"period": period, "arms": chosen, **s105.evaluate_grouped(tickets, actual)})
    return tuple(out)


def choose_arms(context: ChooseContext) -> tuple[str, ...]:
    if context.policy.kind == "static":
        return tuple(arm for arm in context.policy.arms if arm in context.available_arms)
    candidates = [arm for arm in context.policy.arms if arm in context.available_arms]
    scored = [(arm, arm_score(context, arm)) for arm in candidates if arm_passes_gate(context, arm)]
    ranked = sorted(scored, key=lambda item: (-item[1], item[0]))
    return tuple(arm for arm, _ in ranked[: context.policy.budget])


def arm_passes_gate(context: ChooseContext, arm: str) -> bool:
    policy = context.policy
    score = arm_score(context, arm)
    if score < policy.min_long_score:
        return False
    if short_score(context, arm) < policy.min_short_score:
        return False
    if loss_streak(context, arm) >= policy.max_loss_streak:
        return False
    return recent_drawdown(context, arm) <= policy.max_short_drawdown


def arm_score(context: ChooseContext, arm: str) -> float:
    rows = window_rows(context, arm, context.policy.long_window)
    if len(rows) < context.policy.min_history:
        return -999.0
    return score_rows(rows)


def short_score(context: ChooseContext, arm: str) -> float:
    rows = window_rows(context, arm, context.policy.short_window)
    if not rows:
        return 0.0
    return score_rows(rows)


def score_rows(rows: Sequence[Mapping[str, float]]) -> float:
    stake = sum(float(row["stake"]) for row in rows)
    if stake <= 0:
        return -999.0
    no_top = sum(float(row["net_no_top"]) for row in rows)
    dd_ratio = s105.max_drawdown([float(row["net_no_top"]) for row in rows]) / stake
    return float(no_top / stake) - 0.10 * dd_ratio


def window_rows(context: ChooseContext, arm: str, window: int) -> tuple[Mapping[str, float], ...]:
    rows = context.arm_rows.get(arm, {})
    selected = []
    for period in context.past_periods[-window:]:
        if period not in rows:
            continue
        row = rows[period].row
        if float(row["stake"]) > 0:
            selected.append(row)
    return tuple(selected)


def loss_streak(context: ChooseContext, arm: str) -> int:
    rows = context.arm_rows.get(arm, {})
    streak = 0
    for period in reversed(context.past_periods):
        if period not in rows:
            continue
        row = rows[period].row
        if float(row["stake"]) <= 0:
            continue
        if float(row["net_no_top"]) >= 0:
            break
        streak += 1
    return streak


def recent_drawdown(context: ChooseContext, arm: str) -> float:
    rows = window_rows(context, arm, context.policy.short_window)
    return float(s105.max_drawdown([float(row["net_no_top"]) for row in rows]))


def summarize(rows: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    base = s105.summarize_portfolio(rows, name)
    base["skipped_periods"] = int(sum(float(row["stake"]) <= 0 for row in rows))
    return base


def payload_for(context: PayloadContext) -> dict[str, Any]:
    metrics = {name: summarize(rows, name) for name, rows in context.rows_by_policy.items()}
    verdict_row = verdict(metrics)
    return {
        "stage": "stage106_neighbor_router_gates",
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config_payload(context.config, context.policies),
        "eval_range": f"{context.eval_periods[0]}-{context.eval_periods[-1]}",
        "baseline": metrics[BASELINE_POLICY],
        "policy_metrics": metrics,
        "top_policies": top_rows(metrics),
        "block_audit": {name: block_rows(rows) for name, rows in context.rows_by_policy.items()},
        "forward_policies": forward_policies(
            ForwardContext(
                context.policies,
                context.current_arms,
                context.arm_rows,
                context.all_periods,
                frozenset(context.config.extra_actual_numbers),
            )
        ),
        "verdict": verdict_row,
    }


def config_payload(config: Config, policies: Sequence[Policy]) -> dict[str, Any]:
    return {
        "config_path": str(config.config_path),
        "output_dir": str(config.output_dir),
        "eval_periods": config.eval_periods,
        "warmup_periods": config.warmup_periods,
        "extra_actual_period": config.extra_actual_period,
        "extra_actual_numbers": list(config.extra_actual_numbers),
        "policy_count": len(policies),
    }


def top_rows(metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = sorted(metrics.values(), key=lambda row: (-float(row["no_top_roi"]), -float(row["total_net_no_top"]), row["name"]))
    return [dict(row) for row in rows[:20]]


def block_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    blocks = []
    for start in range(0, len(rows), BLOCK_SIZE):
        chunk = rows[start : start + BLOCK_SIZE]
        block = summarize(chunk, "block")
        block.update({"block": len(blocks) + 1, "first_period": chunk[0]["period"], "last_period": chunk[-1]["period"]})
        blocks.append(block)
    return blocks


def forward_policies(context: ForwardContext) -> dict[str, Any]:
    out = {}
    for policy in context.policies:
        if policy.name not in FOCUS_FORWARD:
            continue
        chosen = choose_arms(ChooseContext(policy, context.arm_rows, "forward", context.all_periods, tuple(context.current_arms)))
        tickets = current_tickets(context.current_arms, chosen)
        out[policy.name] = {"arms": chosen, "evaluation": s105.evaluate_grouped(tickets, context.actual)}
    return out


def current_tickets(current_arms: Mapping[str, Any], chosen: Sequence[str]) -> dict[str, tuple[tuple[int, ...], ...]]:
    groups = []
    for arm in chosen:
        by_play = current_arms.get(arm, {}).get("tickets_by_play") or {}
        groups.append({play: tuple(tuple(ticket) for ticket in tickets) for play, tickets in by_play.items()})
    return s105.merge_tickets(groups)


def verdict(metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    best = max(metrics.values(), key=lambda row: (float(row["no_top_roi"]), float(row["total_net_no_top"])))
    baseline = metrics[BASELINE_POLICY]
    lift = float(best["no_top_roi"]) - float(baseline["no_top_roi"])
    return {
        "production_allowed": False,
        "best_policy": best["name"],
        "best_policy_no_top_roi": best["no_top_roi"],
        "lift_vs_baseline": round(lift, 6),
        "block_policy_names": block_policy_names(best["name"]),
        "recommendation": recommendation(best, lift),
        "notes": verdict_notes(best, baseline),
    }


def block_policy_names(best_name: str) -> tuple[str, ...]:
    names = [BASELINE_POLICY, "static_data_halo3_c1", best_name, "adaptive_core_w60_s8_l3_b1"]
    return tuple(dict.fromkeys(names))


def recommendation(best: Mapping[str, Any], lift: float) -> str:
    if lift > 0 and int(best["bet_periods"]) >= 40:
        return "gate layer improved the tested slice, but it remains shadow until max-of-N and forward checks agree"
    return "gate layer did not beat the Stage105 baseline after causal filtering"


def verdict_notes(best: Mapping[str, Any], baseline: Mapping[str, Any]) -> list[str]:
    return [
        f"best bet_periods={best['bet_periods']} skipped={best['skipped_periods']}",
        f"baseline max_drawdown={baseline['max_drawdown']} best max_drawdown={best['max_drawdown']}",
    ]


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage106_neighbor_router_gates_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "stage106_neighbor_router_gates_summary.md").write_text(markdown(payload), encoding="utf-8")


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
    parser.add_argument("--eval-periods", type=int, default=128)
    parser.add_argument("--warmup-periods", type=int, default=120)
    parser.add_argument("--extra-actual", default="")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> Config:
    period, numbers = parse_extra_actual(args.extra_actual)
    return Config(args.config, args.output_dir, int(args.eval_periods), int(args.warmup_periods), period, numbers)


def main() -> None:
    payload = run(config_from_args(parse_args()))
    print(json.dumps({"output_dir": payload["config"]["output_dir"], "verdict": payload["verdict"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
