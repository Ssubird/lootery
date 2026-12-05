"""Stage22: enumerate top20 xuan5 tickets and select one ticket per policy."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.evaluation.calibration_card import (
    CalibrationCardConfig,
    build_calibrated_events,
    current_calibrated_ranking,
)
from co_data_mingpan.evaluation.retrieval_memory import (
    RetrievalMemoryConfig,
    build_ret_v2_events,
    current_ret_v2_ranking,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent
from co_data_mingpan.evaluation.xuan5_ticket_policy import (
    Xuan5TicketPolicyConfig,
    build_policy_decisions,
    current_xuan5_policy_tickets,
    evaluate_xuan5_ticket_decisions,
    unique_fill,
)

STAGE20_PATH = ROOT / "experiments" / "stage20_calibration_card" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v31_xuan5_ticket_policy_20260517"
WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class Stage22Config:
    config_path: str
    output_dir: Path
    candidate_mode: str
    multiplier: int
    windows: tuple[int, ...]
    base_model: str
    front_companion_model: str
    front_model: str
    residual_model: str
    ret_model: str
    mingpan_source_model: str
    mingpan_model: str
    front_depth: int
    calibration_window: int
    min_history: int


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def run(config: Stage22Config) -> dict[str, Any]:
    events_by_name, current_by_name, diagnostics = build_enriched_candidates(config)
    policy_config = xuan5_config(config)
    decisions = build_policy_decisions(events_by_name, config=policy_config)
    reports = {
        f"last{window}": evaluate_xuan5_ticket_decisions(
            decisions,
            events_by_name,
            config=policy_config,
            multiplier=config.multiplier,
            window=window,
        )
        for window in config.windows
    }
    payload = {
        "stage": "stage22_xuan5_ticket_policy",
        "config": report_config(config),
        "candidate_diagnostics": diagnostics,
        "reports": reports,
        "current_tickets": current_xuan5_policy_tickets(
            events_by_name,
            current_by_name,
            config=policy_config,
            multiplier=config.multiplier,
        ),
    }
    write_outputs(payload, config.output_dir)
    return payload


def build_enriched_candidates(config: Stage22Config):
    stage20 = load_experiment_module(STAGE20_PATH, "stage20_for_stage22")
    stage20_config = build_stage20_config(stage20, config)
    events_by_name, current_by_name, diagnostics = stage20.build_candidates(stage20_config)
    add_front_fill(events_by_name, current_by_name, config)
    add_ret_v2(events_by_name, current_by_name, config)
    stage20.add_mingpan_events(events_by_name=events_by_name, current_by_name=current_by_name, config=stage20_config)
    add_calibrated_mingpan(events_by_name, current_by_name, config)
    diagnostics = {**diagnostics, "enriched_candidates": sorted(events_by_name)}
    return events_by_name, current_by_name, diagnostics


def build_stage20_config(stage20: Any, config: Stage22Config):
    return stage20.Stage20Config(
        config_path=config.config_path,
        output_dir=config.output_dir / "_stage20_candidate_cache",
        candidate_mode=config.candidate_mode,
        base_model=config.base_model,
        gate_model=config.residual_model,
        mingpan_model=config.mingpan_source_model,
        output_model=config.mingpan_model,
        calibration_window=config.calibration_window,
        min_history=config.min_history,
        base_weight=1.0,
        gate_weight=0.08,
        calibrated_lift_weight=1.6,
        triple_bonus=0.24,
        confirmed_bonus=0.12,
        width_bonus=0.02,
    )


def add_front_fill(
    events_by_name: dict[str, tuple[RankingEvent, ...]],
    current_by_name: dict[str, tuple[int, ...]],
    config: Stage22Config,
) -> None:
    base = index_by_period(events_by_name[config.base_model])
    companion = index_by_period(events_by_name[config.front_companion_model])
    periods = sorted(set(base) & set(companion), key=int)
    events_by_name[config.front_model] = tuple(
        RankingEvent(
            period=period,
            model=config.front_model,
            ranked=front_fill(companion[period].ranked, base[period].ranked, config.front_depth),
            actual=base[period].actual,
        )
        for period in periods
    )
    current_by_name[config.front_model] = front_fill(
        current_by_name[config.front_companion_model],
        current_by_name[config.base_model],
        config.front_depth,
    )


def add_ret_v2(
    events_by_name: dict[str, tuple[RankingEvent, ...]],
    current_by_name: dict[str, tuple[int, ...]],
    config: Stage22Config,
) -> None:
    ret_config = RetrievalMemoryConfig(
        base_model=config.base_model,
        source_model=config.residual_model,
        output_model=config.ret_model,
        feature_models=(config.base_model, config.residual_model, "gpt_all_four"),
        memory_count=32,
        min_history=30,
        similarity_temperature=0.04,
        base_weight=1.0,
        memory_weight=0.35,
        source_weight=0.10,
    )
    events, _decisions = build_ret_v2_events(events_by_name, config=ret_config)
    current, _decision = current_ret_v2_ranking(events_by_name, current_by_name, config=ret_config)
    events_by_name[config.ret_model] = events
    current_by_name[config.ret_model] = current


def add_calibrated_mingpan(
    events_by_name: dict[str, tuple[RankingEvent, ...]],
    current_by_name: dict[str, tuple[int, ...]],
    config: Stage22Config,
) -> None:
    card_config = CalibrationCardConfig(
        base_model=config.base_model,
        gate_model=config.residual_model,
        mingpan_model=config.mingpan_source_model,
        output_model=config.mingpan_model,
        calibration_window=config.calibration_window,
        min_history=config.min_history,
        base_weight=1.0,
        gate_weight=0.08,
        calibrated_lift_weight=1.6,
        triple_bonus=0.24,
        confirmed_bonus=0.12,
        width_bonus=0.02,
    )
    events, _decisions = build_calibrated_events(events_by_name, config=card_config)
    current, _decision = current_calibrated_ranking(events_by_name, current_by_name, config=card_config)
    events_by_name[config.mingpan_model] = events
    current_by_name[config.mingpan_model] = current


def front_fill(companion: Sequence[int], base: Sequence[int], depth: int) -> tuple[int, ...]:
    return unique_fill(tuple(companion)[: int(depth)], base)


def index_by_period(events: Sequence[RankingEvent]) -> dict[str, RankingEvent]:
    return {event.period: event for event in events}


def xuan5_config(config: Stage22Config) -> Xuan5TicketPolicyConfig:
    return Xuan5TicketPolicyConfig(
        base_model=config.base_model,
        front_model=config.front_model,
        residual_model=config.residual_model,
        ret_model=config.ret_model,
        mingpan_model=config.mingpan_model,
        calibration_window=config.calibration_window,
        min_history=config.min_history,
    )


def report_config(config: Stage22Config) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "candidate_mode": config.candidate_mode,
        "multiplier": config.multiplier,
        "windows": list(config.windows),
        "base_model": config.base_model,
        "front_companion_model": config.front_companion_model,
        "front_model": config.front_model,
        "residual_model": config.residual_model,
        "ret_model": config.ret_model,
        "mingpan_source_model": config.mingpan_source_model,
        "mingpan_model": config.mingpan_model,
        "front_depth": config.front_depth,
        "calibration_window": config.calibration_window,
        "min_history": config.min_history,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage22_xuan5_ticket_policy_report.json", dict(payload))
    (output_dir / "stage22_xuan5_ticket_policy_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage22 Xuan5 Ticket Policy", ""]
    lines.append(f"candidate_mode: `{payload['config']['candidate_mode']}`")
    lines.append(f"multiplier: `{payload['config']['multiplier']}`")
    for name, report in payload["reports"].items():
        lines.extend(["", f"## {name}", ""])
        lines.append("| rank | policy | ROI | ROI no hit5 | hits avg | hit3 | hit4 | hit5 | net | max DD |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(report["score_table"], start=1):
            lines.append(policy_row(index, row))
    lines.extend(["", "## Current Tickets", ""])
    for ticket in payload["current_tickets"]:
        numbers = " ".join(f"{number:02d}" for number in ticket["ticket"])
        lines.append(f"- {ticket['policy']}: {numbers} score={ticket['score']} stake={ticket['stake']}")
    return "\n".join(lines).rstrip() + "\n"


def policy_row(index: int, row: Mapping[str, Any]) -> str:
    return (
        f"| {index} | {row['policy']} | {row['roi']} | {row['roi_without_hit5']} | "
        f"{row['avg_hits']} | {row['hit3_periods']} | {row['hit4_periods']} | "
        f"{row['hit5_periods']} | {row['net_profit']} | {row['max_drawdown']} |"
    )


def parse_windows(raw: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("at least one window is required")
    return values


def parse_args(argv: list[str] | None = None) -> Stage22Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-mode", default="fast_gpt_sources")
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--windows", default="60,120,240")
    parser.add_argument("--base-model", default="gpt_data")
    parser.add_argument("--front-companion-model", default="gpt_data_residual")
    parser.add_argument("--front-model", default="front8_companion_fill_data")
    parser.add_argument("--residual-model", default="gpt_data_residual")
    parser.add_argument("--ret-model", default="ret_v2_blend_gpt_data")
    parser.add_argument("--mingpan-source-model", default="mingpan_line")
    parser.add_argument("--mingpan-model", default="calibrated_mingpan_companion")
    parser.add_argument("--front-depth", type=int, default=8)
    parser.add_argument("--calibration-window", type=int, default=120)
    parser.add_argument("--min-history", type=int, default=40)
    args = parser.parse_args(argv)
    return Stage22Config(
        config_path=args.config,
        output_dir=args.output_dir,
        candidate_mode=args.candidate_mode,
        multiplier=args.multiplier,
        windows=parse_windows(args.windows),
        base_model=args.base_model,
        front_companion_model=args.front_companion_model,
        front_model=args.front_model,
        residual_model=args.residual_model,
        ret_model=args.ret_model,
        mingpan_source_model=args.mingpan_source_model,
        mingpan_model=args.mingpan_model,
        front_depth=args.front_depth,
        calibration_window=args.calibration_window,
        min_history=args.min_history,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
