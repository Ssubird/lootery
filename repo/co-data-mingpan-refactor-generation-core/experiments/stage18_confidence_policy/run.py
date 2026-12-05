"""Stage18: confidence and staking policy on top of dynamic rank portfolios.

This stage converts rank quality into an auditable action policy.  It does not
claim positive expectation; it separates prediction from bankroll/risk control.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.evaluation.evidence_guard import BASE_STAKE, XUAN5_PRIZES, max_drawdown
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report
from co_data_mingpan.fusion.metrics import hit_count

STAGE17_PATH = ROOT / "experiments" / "stage17_dynamic_front_depth" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v27_confidence_policy_20260516"


@dataclass(frozen=True)
class PolicyConfig:
    config_path: str
    output_dir: Path
    model: str
    calibration_window: int
    multiplier: int
    grade_a_top5: float
    grade_a_top8: float
    grade_b_top5: float
    grade_b_top12: float
    max_single_multiplier: int


@dataclass(frozen=True)
class PeriodPolicy:
    period: str
    grade: str
    action: str
    multiplier: int
    reason: str
    diagnostics: dict[str, float]


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_stage17_payload(config: PolicyConfig) -> Mapping[str, Any]:
    stage17 = load_experiment_module(STAGE17_PATH, "stage17_for_stage18")
    stage17_config = stage17.parse_args(
        [
            "--config",
            config.config_path,
            "--output-dir",
            str(config.output_dir / "_stage17_cache"),
            "--output-model",
            config.model,
        ]
    )
    return stage17.run(stage17_config)


def stage17_events(config: PolicyConfig) -> tuple[RankingEvent, ...]:
    stage17 = load_experiment_module(STAGE17_PATH, "stage17_events_for_stage18")
    stage17_config = stage17.parse_args(
        [
            "--config",
            config.config_path,
            "--output-dir",
            str(config.output_dir / "_stage17_cache_events"),
            "--output-model",
            config.model,
        ]
    )
    events_by_name, _current_by_name, _diag = stage17.build_stage14_base(stage17_config)
    policy_config = stage17.dynamic_config(stage17_config)
    dynamic_rows, _decisions = stage17.build_dynamic_front_events(events_by_name, config=policy_config)
    return tuple(dynamic_rows)


def rolling_avg(events: Sequence[RankingEvent], index: int, cut: int, window: int) -> float:
    rows = events[max(0, index - window) : index]
    if not rows:
        return 0.0
    return float(mean(hit_count(event.ranked[:cut], event.actual) for event in rows))


def choose_policy(events: Sequence[RankingEvent], index: int, config: PolicyConfig) -> PeriodPolicy:
    event = events[index]
    top5 = rolling_avg(events, index, 5, config.calibration_window)
    top8 = rolling_avg(events, index, 8, config.calibration_window)
    top12 = rolling_avg(events, index, 12, config.calibration_window)
    diagnostics = {"rolling_top5": top5, "rolling_top8": top8, "rolling_top12": top12}
    if index < max(30, config.calibration_window // 2):
        return PeriodPolicy(event.period, "C", "observe_only", 0, "warmup", diagnostics)
    if top5 >= config.grade_a_top5 and top8 >= config.grade_a_top8:
        return PeriodPolicy(event.period, "A", "xuan5_single", min(config.multiplier, config.max_single_multiplier), "top5_and_top8_calibrated_strong", diagnostics)
    if top5 >= config.grade_b_top5 or top12 >= config.grade_b_top12:
        return PeriodPolicy(event.period, "B", "xuan5_single", 1, "moderate_rank_quality", diagnostics)
    if top12 >= 3.0:
        return PeriodPolicy(event.period, "C", "observe_only", 0, "wide_rank_ok_but_front_uncertain", diagnostics)
    return PeriodPolicy(event.period, "D", "no_bet", 0, "rank_confidence_low", diagnostics)


def backtest_policy(events: Sequence[RankingEvent], policies: Sequence[PeriodPolicy]) -> dict[str, Any]:
    by_period = {event.period: event for event in events}
    nets: list[float] = []
    gross_values: list[float] = []
    hit_values: list[int] = []
    costs: list[float] = []
    grade_counts: dict[str, int] = {}
    action_counts: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    for policy in policies:
        grade_counts[policy.grade] = grade_counts.get(policy.grade, 0) + 1
        action_counts[policy.action] = action_counts.get(policy.action, 0) + 1
        event = by_period[policy.period]
        if policy.action == "xuan5_single" and policy.multiplier > 0:
            hits = hit_count(event.ranked[:5], event.actual)
            cost = BASE_STAKE * policy.multiplier
            gross = XUAN5_PRIZES.get(hits, 0.0) * policy.multiplier
            net = gross - cost
        else:
            hits = 0
            cost = 0.0
            gross = 0.0
            net = 0.0
        costs.append(cost)
        gross_values.append(gross)
        net_values = net
        nets.append(net_values)
        hit_values.append(hits)
        rows.append({"period": policy.period, "grade": policy.grade, "action": policy.action, "multiplier": policy.multiplier, "hits": hits, "cost": cost, "gross": gross, "net": net})
    total_cost = sum(costs)
    total_gross = sum(gross_values)
    total_net = sum(nets)
    cumulative: list[float] = []
    acc = 0.0
    for net in nets:
        acc += net
        cumulative.append(acc)
    gross_without_hit5 = sum(0.0 if hits >= 5 else gross for hits, gross in zip(hit_values, gross_values))
    return {
        "period_count": len(policies),
        "bet_period_count": sum(cost > 0 for cost in costs),
        "total_cost": round(total_cost, 4),
        "gross_prize": round(total_gross, 4),
        "net_profit": round(total_net, 4),
        "roi": round(total_net / total_cost, 6) if total_cost else 0.0,
        "roi_without_hit5": round((gross_without_hit5 - total_cost) / total_cost, 6) if total_cost else 0.0,
        "max_drawdown": round(max_drawdown(cumulative), 4),
        "grade_counts": grade_counts,
        "action_counts": action_counts,
        "hit5_count": sum(value == 5 for value in hit_values),
        "hit4_count": sum(value == 4 for value in hit_values),
        "hit3_count": sum(value == 3 for value in hit_values),
        "tail_rows": rows[-20:],
    }


def run(config: PolicyConfig) -> dict[str, Any]:
    stage17_payload = build_stage17_payload(config)
    events = tuple(sorted(stage17_events(config), key=lambda event: int(event.period)))
    policies = tuple(choose_policy(events, index, config) for index in range(len(events)))
    payload = {
        "stage": "stage18_confidence_policy",
        "config": report_config(config),
        "rank_report": {
            "last60": ranking_report(events, cuts=(5, 8, 12, 20), window=60, baseline_name=None),
            "last120": ranking_report(events, cuts=(5, 8, 12, 20), window=120, baseline_name=None),
            "last240": ranking_report(events, cuts=(5, 8, 12, 20), window=240, baseline_name=None),
        },
        "policy_backtest": backtest_policy(events, policies),
        "current_prediction": stage17_payload.get("current_prediction", {}).get(config.model, []),
        "current_decision": stage17_payload.get("current_decision", {}),
        "policy_tail": [policy.__dict__ for policy in policies[-20:]],
    }
    write_outputs(payload, config.output_dir)
    return payload


def report_config(config: PolicyConfig) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "model": config.model,
        "calibration_window": config.calibration_window,
        "multiplier": config.multiplier,
        "grade_a_top5": config.grade_a_top5,
        "grade_a_top8": config.grade_a_top8,
        "grade_b_top5": config.grade_b_top5,
        "grade_b_top12": config.grade_b_top12,
        "max_single_multiplier": config.max_single_multiplier,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage18_confidence_policy_report.json", dict(payload))
    (output_dir / "stage18_confidence_policy_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    policy = payload["policy_backtest"]
    lines = ["# Stage18 Confidence Policy", ""]
    lines.append(f"model: `{payload['config']['model']}`")
    lines.append("")
    lines.append("## Policy backtest")
    lines.append("")
    lines.append(f"- bet periods: {policy['bet_period_count']} / {policy['period_count']}")
    lines.append(f"- ROI: {policy['roi']}")
    lines.append(f"- ROI without hit5: {policy['roi_without_hit5']}")
    lines.append(f"- net: {policy['net_profit']}")
    lines.append(f"- max drawdown: {policy['max_drawdown']}")
    lines.append(f"- grade counts: `{policy['grade_counts']}`")
    lines.append("")
    lines.append("## Current")
    lines.append("")
    lines.append(f"decision: `{payload['current_decision']}`")
    current = payload.get("current_prediction") or []
    lines.append(f"prediction: {' '.join(f'{int(value):02d}' for value in current[:20])}")
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> PolicyConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default="dynamic_front_depth_gpt_data")
    parser.add_argument("--calibration-window", type=int, default=120)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--grade-a-top5", type=float, default=1.80)
    parser.add_argument("--grade-a-top8", type=float, default=2.60)
    parser.add_argument("--grade-b-top5", type=float, default=1.60)
    parser.add_argument("--grade-b-top12", type=float, default=3.45)
    parser.add_argument("--max-single-multiplier", type=int, default=5)
    args = parser.parse_args(argv)
    return PolicyConfig(
        config_path=args.config,
        output_dir=args.output_dir,
        model=args.model,
        calibration_window=args.calibration_window,
        multiplier=args.multiplier,
        grade_a_top5=args.grade_a_top5,
        grade_a_top8=args.grade_a_top8,
        grade_b_top5=args.grade_b_top5,
        grade_b_top12=args.grade_b_top12,
        max_single_multiplier=args.max_single_multiplier,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
