"""Stage21: compare Keno8 multi-play ticket policies from existing rankings."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from co_data_mingpan.config import DEFAULT_CONFIG
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.evaluation.multi_play_policy import (
    MultiPlayStrategy,
    current_strategy_plans,
    default_multi_play_strategies,
    evaluate_multi_play,
    random_ev_by_play,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent

STAGE20_PATH = ROOT / "experiments" / "stage20_calibration_card" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v30_multi_play_policy_20260517"
WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class Stage21Config:
    config_path: str
    output_dir: Path
    candidate_mode: str
    multiplier: int
    windows: tuple[int, ...]
    base_model: str
    gate_model: str
    mingpan_model: str


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_candidates(config: Stage21Config):
    stage20 = load_experiment_module(STAGE20_PATH, "stage20_for_stage21")
    stage20_config = stage20.Stage20Config(
        config_path=config.config_path,
        output_dir=config.output_dir / "_stage20_candidate_cache",
        candidate_mode=config.candidate_mode,
        base_model=config.base_model,
        gate_model=config.gate_model,
        mingpan_model=config.mingpan_model,
        output_model="calibrated_mingpan_companion",
        calibration_window=120,
        min_history=40,
        base_weight=1.0,
        gate_weight=0.08,
        calibrated_lift_weight=1.6,
        triple_bonus=0.24,
        confirmed_bonus=0.12,
        width_bonus=0.02,
    )
    return stage20.build_candidates(stage20_config)


def run(config: Stage21Config) -> dict[str, Any]:
    events_by_name, current_by_name, diagnostics = build_candidates(config)
    strategies = default_multi_play_strategies()
    events = selected_events(events_by_name, strategies)
    reports = {
        f"last{window}": evaluate_multi_play(
            events,
            strategies,
            multiplier=config.multiplier,
            window=window,
        )
        for window in config.windows
    }
    payload = {
        "stage": "stage21_multi_play_policy",
        "config": report_config(config),
        "candidate_diagnostics": diagnostics,
        "random_ev": random_ev_by_play(multiplier=config.multiplier),
        "reports": reports,
        "current_plans": current_strategy_plans(current_by_name, strategies, multiplier=config.multiplier),
    }
    write_outputs(payload, config.output_dir)
    return payload


def selected_events(
    events_by_name: Mapping[str, tuple[RankingEvent, ...]],
    strategies: tuple[MultiPlayStrategy, ...],
) -> list[RankingEvent]:
    rows: list[RankingEvent] = []
    model_names = sorted({strategy.ranking_name for strategy in strategies})
    for name in model_names:
        if name not in events_by_name:
            raise KeyError(f"missing ranking events for {name}")
        rows.extend(events_by_name[name])
    return rows


def report_config(config: Stage21Config) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "candidate_mode": config.candidate_mode,
        "multiplier": config.multiplier,
        "windows": list(config.windows),
        "base_model": config.base_model,
        "gate_model": config.gate_model,
        "mingpan_model": config.mingpan_model,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage21_multi_play_policy_report.json", dict(payload))
    (output_dir / "stage21_multi_play_policy_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage21 Multi-play Policy", ""]
    lines.append(f"candidate_mode: `{payload['config']['candidate_mode']}`")
    lines.append(f"multiplier: `{payload['config']['multiplier']}`")
    for window_name, report in payload["reports"].items():
        lines.extend(["", f"## {window_name}", ""])
        lines.append("| rank | strategy | play | ROI | ROI no top | stake | net | max DD | top periods |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(report["score_table"][:16], start=1):
            lines.append(score_row(index, row))
    lines.extend(["", "## Current Plans", ""])
    for plan in payload["current_plans"]:
        tickets = "; ".join(" ".join(f"{number:02d}" for number in ticket) for ticket in plan["tickets"][:6])
        suffix = "" if len(plan["tickets"]) <= 6 else f"; ... +{len(plan['tickets']) - 6}"
        lines.append(
            f"- {plan['strategy']} `{plan['play']}` cost={plan['stake']} tickets={plan['ticket_count']}: {tickets}{suffix}"
        )
    return "\n".join(lines).rstrip() + "\n"


def score_row(index: int, row: Mapping[str, Any]) -> str:
    return (
        f"| {index} | {row['strategy']} | {row['play']} | {row['roi']} | "
        f"{row['roi_without_top_prize']} | {row['total_stake']} | {row['net_profit']} | "
        f"{row['max_drawdown']} | {row['top_prize_periods']} |"
    )


def parse_windows(value: str) -> tuple[int, ...]:
    windows = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not windows:
        raise ValueError("at least one window is required")
    return windows


def parse_args(argv: list[str] | None = None) -> Stage21Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-mode", default="fast_gpt_sources")
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--windows", default="60,120,240")
    parser.add_argument("--base-model", default="gpt_data")
    parser.add_argument("--gate-model", default="gpt_data_residual")
    parser.add_argument("--mingpan-model", default="mingpan_line")
    args = parser.parse_args(argv)
    return Stage21Config(
        config_path=args.config,
        output_dir=args.output_dir,
        candidate_mode=args.candidate_mode,
        multiplier=int(args.multiplier),
        windows=parse_windows(args.windows),
        base_model=args.base_model,
        gate_model=args.gate_model,
        mingpan_model=args.mingpan_model,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
