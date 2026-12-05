"""Stage23: rolling selector between raw and controlled xuan5 ticket policies."""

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
from co_data_mingpan.evaluation.adaptive_ticket_policy import (
    AdaptiveTicketPolicyConfig,
    adaptive_summary,
    build_adaptive_rows,
    choose_current_policy,
)
from co_data_mingpan.evaluation.xuan5_ticket_policy import (
    actual_index,
    build_policy_decisions,
    current_xuan5_policy_tickets,
    evaluate_decision,
    score_table,
    summarize_rows,
)

STAGE22_PATH = ROOT / "experiments" / "stage22_xuan5_ticket_policy" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v33_adaptive_xuan5_policy_20260517"
WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class Stage23Config:
    config_path: str
    output_dir: Path
    candidate_mode: str
    multiplier: int
    windows: tuple[int, ...]
    calibration_window: int
    min_history: int
    margin: float


def load_stage22():
    spec = importlib.util.spec_from_file_location("stage22_for_stage23", STAGE22_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Stage22 from {STAGE22_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["stage22_for_stage23"] = module
    spec.loader.exec_module(module)
    return module


def run(config: Stage23Config) -> dict[str, Any]:
    stage22 = load_stage22()
    stage22_config = build_stage22_config(stage22, config)
    events_by_name, current_by_name, diagnostics = stage22.build_enriched_candidates(stage22_config)
    policy_config = stage22.xuan5_config(stage22_config)
    decisions = build_policy_decisions(events_by_name, config=policy_config)
    rows = evaluated_rows(
        decisions,
        events_by_name=events_by_name,
        base_model=policy_config.base_model,
        multiplier=config.multiplier,
    )
    adaptive_rows = build_adaptive_rows(rows, config=adaptive_config(config))
    all_rows = [*rows, *adaptive_rows]
    current_policy = choose_current_policy(rows, config=adaptive_config(config))
    payload = {
        "stage": "stage23_adaptive_xuan5_policy",
        "config": report_config(config),
        "candidate_diagnostics": diagnostics,
        "adaptive_summary": adaptive_summary(adaptive_rows),
        "reports": {f"last{window}": report_window(all_rows, window) for window in config.windows},
        "current_selection": current_selection(
            current_by_name=current_by_name,
            events_by_name=events_by_name,
            current_policy=current_policy,
            policy_config=policy_config,
            multiplier=config.multiplier,
        ),
    }
    write_outputs(payload, config.output_dir)
    return payload


def build_stage22_config(stage22: Any, config: Stage23Config):
    args = [
        "--config",
        config.config_path,
        "--candidate-mode",
        config.candidate_mode,
        "--multiplier",
        str(config.multiplier),
        "--output-dir",
        str(config.output_dir / "_stage22_cache"),
    ]
    return stage22.parse_args(args)


def adaptive_config(config: Stage23Config) -> AdaptiveTicketPolicyConfig:
    return AdaptiveTicketPolicyConfig(
        calibration_window=config.calibration_window,
        min_history=config.min_history,
        margin=config.margin,
    )


def evaluated_rows(
    decisions: Sequence[Any],
    *,
    events_by_name: Mapping[str, Sequence[Any]],
    base_model: str,
    multiplier: int,
) -> list[dict[str, Any]]:
    actual = actual_index(events_by_name, base_model)
    return [evaluate_decision(decision, actual[decision.period], multiplier) for decision in decisions]


def report_window(rows: Sequence[Mapping[str, Any]], window: int) -> dict[str, Any]:
    periods = tuple(sorted({str(row["period"]) for row in rows}, key=int))[-int(window) :]
    keep = set(periods)
    scoped = [row for row in rows if str(row["period"]) in keep]
    summary = summarize_rows(scoped)
    return {
        "window": int(window),
        "period_count": len(periods),
        "summary": summary,
        "score_table": score_table(summary),
    }


def current_selection(
    *,
    current_by_name: Mapping[str, Sequence[int]],
    events_by_name: Mapping[str, Sequence[Any]],
    current_policy: str,
    policy_config: Any,
    multiplier: int,
) -> dict[str, Any]:
    tickets = current_xuan5_policy_tickets(events_by_name, current_by_name, config=policy_config, multiplier=multiplier)
    by_policy = {str(row["policy"]): row for row in tickets}
    selected = dict(by_policy[current_policy])
    selected["selected_policy"] = current_policy
    selected["output_policy"] = AdaptiveTicketPolicyConfig().output_policy
    return selected


def report_config(config: Stage23Config) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "candidate_mode": config.candidate_mode,
        "multiplier": config.multiplier,
        "windows": list(config.windows),
        "calibration_window": config.calibration_window,
        "min_history": config.min_history,
        "margin": config.margin,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage23_adaptive_xuan5_policy_report.json", dict(payload))
    (output_dir / "stage23_adaptive_xuan5_policy_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage23 Adaptive Xuan5 Policy", ""]
    lines.append(f"adaptive_summary: `{payload['adaptive_summary']}`")
    for name, report in payload["reports"].items():
        lines.extend(["", f"## {name}", ""])
        lines.append("| rank | policy | ROI | ROI no hit5 | avg | hit3 | hit4 | hit5 | net | DD |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for index, row in enumerate(report["score_table"], start=1):
            lines.append(row_md(index, row))
    current = payload["current_selection"]
    lines.extend(["", "## Current Selection", ""])
    lines.append(f"selected_policy: `{current['selected_policy']}`")
    lines.append("ticket: " + " ".join(f"{int(number):02d}" for number in current["ticket"]))
    return "\n".join(lines).rstrip() + "\n"


def row_md(index: int, row: Mapping[str, Any]) -> str:
    return (
        f"| {index} | {row['policy']} | {row['roi']} | {row['roi_without_hit5']} | "
        f"{row['avg_hits']} | {row['hit3_periods']} | {row['hit4_periods']} | {row['hit5_periods']} | "
        f"{row['net_profit']} | {row['max_drawdown']} |"
    )


def parse_windows(raw: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("at least one window is required")
    return values


def parse_args(argv: list[str] | None = None) -> Stage23Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-mode", default="fast_gpt_sources")
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--windows", default="60,120,240")
    parser.add_argument("--calibration-window", type=int, default=60)
    parser.add_argument("--min-history", type=int, default=40)
    parser.add_argument("--margin", type=float, default=0.0)
    args = parser.parse_args(argv)
    return Stage23Config(
        config_path=args.config,
        output_dir=args.output_dir,
        candidate_mode=args.candidate_mode,
        multiplier=args.multiplier,
        windows=parse_windows(args.windows),
        calibration_window=args.calibration_window,
        min_history=args.min_history,
        margin=args.margin,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
