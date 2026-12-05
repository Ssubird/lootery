"""Stage17: dynamic front-depth selection for gpt_data + source_gate.

The fixed stage14 recipe ``front8_gate_fill_data`` was useful but not uniformly
best.  Stage17 keeps the same ingredients and lets a low-degree rule decide
whether the current period should use 0/5/8/12 source-gate front slots.
"""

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
from co_data_mingpan.evaluation.rank_policy import (
    DynamicFrontDepthConfig,
    build_dynamic_front_events,
    current_dynamic_ranking,
    decision_summary,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report

STAGE14_PATH = ROOT / "experiments" / "stage14_rank_portfolio" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v26_dynamic_front_depth_20260516"
CUTS = (5, 8, 12, 20)
WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class Stage17Config:
    config_path: str
    output_dir: Path
    base_model: str
    front_model: str
    output_model: str
    min_history: int
    rolling_short: int
    rolling_medium: int
    rolling_long: int
    gate_top8_lift_threshold: float
    gate_top5_weak_threshold: float
    safe_overlap20: int
    disagreement_overlap20: int


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_stage14_base(config: Stage17Config) -> tuple[dict[str, tuple[RankingEvent, ...]], dict[str, tuple[int, ...]], Mapping[str, Any]]:
    stage14 = load_experiment_module(STAGE14_PATH, "stage14_for_stage17")
    stage14_config = stage14.parse_args(
        [
            "--config",
            config.config_path,
            "--output-dir",
            str(config.output_dir / "_stage14_cache"),
        ]
    )
    stage11 = stage14.load_experiment_module(stage14.STAGE11_PATH, "stage11_for_stage17")
    gate_config = stage14.build_stage11_config(stage11, stage14_config)
    base, current, diagnostics = stage14.base_events(stage11, gate_config)
    recipes = stage14.recipe_grid()
    recipe_rows = stage14.recipe_events(base, recipes)
    events_by_name: dict[str, tuple[RankingEvent, ...]] = {name: tuple(rows) for name, rows in base.items()}
    for recipe in recipes:
        events_by_name[recipe.name] = tuple(event for event in recipe_rows if event.model == recipe.name)
    current_by_name = {name: tuple(values) for name, values in current.items()}
    current_by_name.update({name: tuple(values) for name, values in stage14.current_recipes(current, recipes).items()})
    return events_by_name, current_by_name, diagnostics


def dynamic_config(config: Stage17Config) -> DynamicFrontDepthConfig:
    return DynamicFrontDepthConfig(
        base_model=config.base_model,
        front_model=config.front_model,
        output_model=config.output_model,
        min_history=config.min_history,
        rolling_short=config.rolling_short,
        rolling_medium=config.rolling_medium,
        rolling_long=config.rolling_long,
        gate_top8_lift_threshold=config.gate_top8_lift_threshold,
        gate_top5_weak_threshold=config.gate_top5_weak_threshold,
        safe_overlap20=config.safe_overlap20,
        disagreement_overlap20=config.disagreement_overlap20,
    )


def run(config: Stage17Config) -> dict[str, Any]:
    events_by_name, current_by_name, gate_diagnostics = build_stage14_base(config)
    policy_config = dynamic_config(config)
    dynamic_rows, decisions = build_dynamic_front_events(events_by_name, config=policy_config)
    events = []
    for name in sorted({config.base_model, config.front_model, "front5_gate_fill_data", "front8_gate_fill_data", "front12_gate_fill_data", "gpt_data_residual"}):
        events.extend(events_by_name.get(name, ()))
    events.extend(dynamic_rows)
    current_dynamic, current_decision = current_dynamic_ranking(
        current_base=current_by_name[config.base_model],
        current_front=current_by_name[config.front_model],
        decisions=decisions,
        config=policy_config,
    )
    current_prediction = {name: list(values[:20]) for name, values in current_by_name.items() if name in {config.base_model, config.front_model, "front8_gate_fill_data", "gpt_data_residual"}}
    current_prediction[config.output_model] = list(current_dynamic[:20])
    reports = {
        "full": ranking_report(events, cuts=CUTS, baseline_name=config.base_model),
        "last60": ranking_report(events, cuts=CUTS, window=60, baseline_name=config.base_model),
        "last120": ranking_report(events, cuts=CUTS, window=120, baseline_name=config.base_model),
        "last240": ranking_report(events, cuts=CUTS, window=240, baseline_name=config.base_model),
    }
    payload = {
        "stage": "stage17_dynamic_front_depth",
        "config": report_config(config),
        "gate_diagnostics_tail": gate_diagnostics,
        "decision_summary": decision_summary(decisions),
        "current_decision": current_decision.__dict__,
        "reports": reports,
        "current_prediction": current_prediction,
        "score_table": score_table(reports),
    }
    write_outputs(payload, config.output_dir)
    return payload


def report_config(config: Stage17Config) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "base_model": config.base_model,
        "front_model": config.front_model,
        "output_model": config.output_model,
        "min_history": config.min_history,
        "rolling_short": config.rolling_short,
        "rolling_medium": config.rolling_medium,
        "rolling_long": config.rolling_long,
        "gate_top8_lift_threshold": config.gate_top8_lift_threshold,
        "gate_top5_weak_threshold": config.gate_top5_weak_threshold,
        "safe_overlap20": config.safe_overlap20,
        "disagreement_overlap20": config.disagreement_overlap20,
    }


def metric_avg(row: Mapping[str, Any], cut: int) -> float:
    return float(row.get(f"top{cut}", {}).get("avg", 0.0))


def weighted_score(row: Mapping[str, Any]) -> float:
    return 0.12 * metric_avg(row, 5) + 0.18 * metric_avg(row, 8) + 0.30 * metric_avg(row, 12) + 0.40 * metric_avg(row, 20)


def score_table(reports: Mapping[str, Any]) -> list[dict[str, Any]]:
    summary = reports["last240"]["summary"]
    rows = []
    for model, metrics in sorted(summary.items()):
        rows.append(
            {
                "model": model,
                "robust_score": round(weighted_score(metrics), 6),
                "top5": metric_avg(metrics, 5),
                "top8": metric_avg(metrics, 8),
                "top12": metric_avg(metrics, 12),
                "top20": metric_avg(metrics, 20),
            }
        )
    return sorted(rows, key=lambda row: (row["robust_score"], row["top20"], row["top12"]), reverse=True)


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage17_dynamic_front_depth_report.json", dict(payload))
    (output_dir / "stage17_dynamic_front_depth_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage17 Dynamic Front Depth", ""]
    lines.append(f"base: `{payload['config']['base_model']}`, front: `{payload['config']['front_model']}`")
    lines.append("")
    lines.append("## Decision summary")
    lines.append("")
    lines.append(f"depth_counts: `{payload['decision_summary']['depth_counts']}`")
    lines.append(f"reason_counts: `{payload['decision_summary']['reason_counts']}`")
    lines.append("")
    lines.append("## Score table last240")
    lines.append("")
    lines.append("| rank | model | robust | top5 | top8 | top12 | top20 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for index, row in enumerate(payload["score_table"], start=1):
        lines.append(f"| {index} | {row['model']} | {row['robust_score']} | {row['top5']} | {row['top8']} | {row['top12']} | {row['top20']} |")
    lines.extend(["", "## Current prediction", ""])
    lines.append(f"decision: `{payload['current_decision']['reason']}`, depth={payload['current_decision']['depth']}")
    for name, ranking in sorted(payload["current_prediction"].items()):
        lines.append(f"- {name}: {' '.join(f'{int(value):02d}' for value in ranking[:20])}")
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> Stage17Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--base-model", default="gpt_data")
    parser.add_argument("--front-model", default="source_gate")
    parser.add_argument("--output-model", default="dynamic_front_depth_gpt_data")
    parser.add_argument("--min-history", type=int, default=30)
    parser.add_argument("--rolling-short", type=int, default=20)
    parser.add_argument("--rolling-medium", type=int, default=40)
    parser.add_argument("--rolling-long", type=int, default=80)
    parser.add_argument("--gate-top8-lift-threshold", type=float, default=0.05)
    parser.add_argument("--gate-top5-weak-threshold", type=float, default=-0.12)
    parser.add_argument("--safe-overlap20", type=int, default=8)
    parser.add_argument("--disagreement-overlap20", type=int, default=5)
    args = parser.parse_args(argv)
    return Stage17Config(
        config_path=args.config,
        output_dir=args.output_dir,
        base_model=args.base_model,
        front_model=args.front_model,
        output_model=args.output_model,
        min_history=args.min_history,
        rolling_short=args.rolling_short,
        rolling_medium=args.rolling_medium,
        rolling_long=args.rolling_long,
        gate_top8_lift_threshold=args.gate_top8_lift_threshold,
        gate_top5_weak_threshold=args.gate_top5_weak_threshold,
        safe_overlap20=args.safe_overlap20,
        disagreement_overlap20=args.disagreement_overlap20,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
