"""Stage20: per-number calibration card with controlled mingpan companion."""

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

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.constants import KENO8_NUMBERS
from co_data_mingpan.data.json_io import write_json
from co_data_mingpan.evaluation.calibration_card import (
    CalibrationCardConfig,
    build_calibrated_events,
    calibration_summary,
    current_calibrated_ranking,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report
from co_data_mingpan.models.source_conditioning import current_source_rankings, source_rankings_by_period
from co_data_mingpan.sources.source_set import build_source_set

STAGE17_PATH = ROOT / "experiments" / "stage17_dynamic_front_depth" / "run.py"
STAGE14_PATH = ROOT / "experiments" / "stage14_rank_portfolio" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v29_calibration_card_20260516"
BASELINE_MODELS = ("gpt_data", "gpt_data_residual", "gpt_all_four", "front8_gate_fill_data", "source_gate")
CUTS = (5, 8, 12, 20)
WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class Stage20Config:
    config_path: str
    output_dir: Path
    candidate_mode: str
    base_model: str
    gate_model: str
    mingpan_model: str
    output_model: str
    calibration_window: int
    min_history: int
    base_weight: float
    gate_weight: float
    calibrated_lift_weight: float
    triple_bonus: float
    confirmed_bonus: float
    width_bonus: float


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_stage17_base(config: Stage20Config):
    stage17 = load_experiment_module(STAGE17_PATH, "stage17_for_stage20")
    stage17_config = stage17.parse_args(
        [
            "--config",
            config.config_path,
            "--output-dir",
            str(config.output_dir / "_stage17_cache"),
        ]
    )
    return stage17.build_stage14_base(stage17_config)


def build_fast_gpt_sources(config: Stage20Config):
    stage14 = load_experiment_module(STAGE14_PATH, "stage14_for_stage20_fast")
    stage14_config = stage14.parse_args(
        [
            "--config",
            config.config_path,
            "--output-dir",
            str(config.output_dir / "_stage14_fast_cache"),
        ]
    )
    stage11 = stage14.load_experiment_module(stage14.STAGE11_PATH, "stage11_for_stage20_fast")
    gate_config = stage14.build_stage11_config(stage11, stage14_config)
    stage7 = stage11.load_experiment_module(stage11.STAGE7_PATH, "stage7_for_stage20_fast")
    app_config = stage11.load_config(config.config_path)
    rows = stage11.read_json(app_config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    base_events, base_current = stage11.build_stage7_base_events(stage7, rows, gate_config)
    set_events = tuple(event for event in base_events if event.model == "set_head")
    if not set_events:
        raise ValueError("stage7 did not produce set_head events")
    events_by_name = {"gpt_set": stage11.rename_events(set_events, "gpt_set")}
    events_by_name.update(stage11.source_candidate_events(rows, set_events, gate_config))
    current_by_name = {"gpt_set": tuple(base_current["set_head"])}
    current_by_name.update(stage11.current_source_candidates(rows, current_by_name["gpt_set"], gate_config))
    diagnostics = {"candidate_mode": "fast_gpt_sources", "candidates": sorted(events_by_name)}
    return events_by_name, current_by_name, diagnostics


def build_candidates(config: Stage20Config):
    if config.candidate_mode == "stage14_full":
        return build_stage17_base(config)
    if config.candidate_mode == "fast_gpt_sources":
        return build_fast_gpt_sources(config)
    raise ValueError("candidate_mode must be stage14_full or fast_gpt_sources")


def extend_ranking(values) -> tuple[int, ...]:
    seen = set()
    ranking = []
    for number in [*values, *KENO8_NUMBERS]:
        value = int(number)
        if value not in seen:
            ranking.append(value)
            seen.add(value)
    return tuple(ranking)


def add_mingpan_events(
    *,
    events_by_name: dict[str, tuple[RankingEvent, ...]],
    current_by_name: dict[str, tuple[int, ...]],
    config: Stage20Config,
) -> None:
    app_config = load_config(config.config_path)
    source_set = build_source_set(app_config)
    mapping = source_rankings_by_period(source_set.historical, (config.mingpan_model,), top_k=80)
    current = current_source_rankings(source_set, (config.mingpan_model,), top_k=80)
    by_base = {event.period: event for event in events_by_name[config.base_model]}
    rows = []
    for period, source_rows in mapping.items():
        if period in by_base and source_rows:
            rows.append(RankingEvent(period, config.mingpan_model, extend_ranking(source_rows[0]), by_base[period].actual))
    if not rows:
        raise ValueError(f"no historical rows for {config.mingpan_model}")
    events_by_name[config.mingpan_model] = tuple(sorted(rows, key=lambda row: int(row.period)))
    if not current:
        raise ValueError(f"no current source row for {config.mingpan_model}")
    current_by_name[config.mingpan_model] = extend_ranking(current[0])


def card_config(config: Stage20Config) -> CalibrationCardConfig:
    return CalibrationCardConfig(
        base_model=config.base_model,
        gate_model=config.gate_model,
        mingpan_model=config.mingpan_model,
        output_model=config.output_model,
        calibration_window=config.calibration_window,
        min_history=config.min_history,
        base_weight=config.base_weight,
        gate_weight=config.gate_weight,
        calibrated_lift_weight=config.calibrated_lift_weight,
        triple_bonus=config.triple_bonus,
        confirmed_bonus=config.confirmed_bonus,
        width_bonus=config.width_bonus,
    )


def score_table(reports: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for model, metrics in sorted(reports["last240"]["summary"].items()):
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


def metric_avg(row: Mapping[str, Any], cut: int) -> float:
    return float(row.get(f"top{cut}", {}).get("avg", 0.0))


def weighted_score(row: Mapping[str, Any]) -> float:
    return 0.12 * metric_avg(row, 5) + 0.18 * metric_avg(row, 8) + 0.30 * metric_avg(row, 12) + 0.40 * metric_avg(row, 20)


def run(config: Stage20Config) -> dict[str, Any]:
    events_by_name, current_by_name, gate_diagnostics = build_candidates(config)
    add_mingpan_events(events_by_name=events_by_name, current_by_name=current_by_name, config=config)
    calibrated, decisions = build_calibrated_events(events_by_name, config=card_config(config))
    current_ranked, current_decision = current_calibrated_ranking(events_by_name, current_by_name, config=card_config(config))
    events = selected_events(events_by_name, (*BASELINE_MODELS, config.mingpan_model))
    events.extend(calibrated)
    reports = {f"last{window}": ranking_report(events, cuts=CUTS, window=window, baseline_name=config.base_model) for window in WINDOWS}
    payload = {
        "stage": "stage20_calibration_card",
        "config": report_config(config),
        "gate_diagnostics_tail": gate_diagnostics,
        "calibration_summary": calibration_summary(decisions),
        "current_decision": current_decision.__dict__,
        "reports": reports,
        "score_table": score_table(reports),
        "current_prediction": current_predictions(current_by_name, current_ranked, config),
    }
    write_outputs(payload, config.output_dir)
    return payload


def selected_events(events_by_name: Mapping[str, tuple[RankingEvent, ...]], models: tuple[str, ...]) -> list[RankingEvent]:
    rows: list[RankingEvent] = []
    for model in models:
        rows.extend(events_by_name.get(model, ()))
    return rows


def current_predictions(current_by_name: Mapping[str, tuple[int, ...]], current_ranked: tuple[int, ...], config: Stage20Config) -> dict[str, list[int]]:
    keep = (*BASELINE_MODELS, config.mingpan_model)
    result = {name: list(current_by_name[name][:20]) for name in keep if name in current_by_name}
    result[config.output_model] = list(current_ranked[:20])
    return result


def report_config(config: Stage20Config) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "candidate_mode": config.candidate_mode,
        "base_model": config.base_model,
        "gate_model": config.gate_model,
        "mingpan_model": config.mingpan_model,
        "output_model": config.output_model,
        "calibration_window": config.calibration_window,
        "min_history": config.min_history,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage20_calibration_card_report.json", dict(payload))
    (output_dir / "stage20_calibration_card_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage20 Calibration Card", ""]
    lines.append(f"output_model: `{payload['config']['output_model']}`")
    lines.append(f"calibration_summary: `{payload['calibration_summary']}`")
    lines.extend(["", "## Score table last240", ""])
    lines.append("| rank | model | robust | top5 | top8 | top12 | top20 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for index, row in enumerate(payload["score_table"], start=1):
        lines.append(f"| {index} | {row['model']} | {row['robust_score']} | {row['top5']} | {row['top8']} | {row['top12']} | {row['top20']} |")
    lines.extend(["", "## Current prediction", ""])
    lines.append(f"current_decision: `{payload['current_decision']}`")
    for name, ranking in sorted(payload["current_prediction"].items()):
        lines.append(f"- {name}: {' '.join(f'{int(value):02d}' for value in ranking[:20])}")
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> Stage20Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-mode", default="fast_gpt_sources")
    parser.add_argument("--base-model", default="gpt_data")
    parser.add_argument("--gate-model", default="gpt_data_residual")
    parser.add_argument("--mingpan-model", default="mingpan_line")
    parser.add_argument("--output-model", default="calibrated_mingpan_companion")
    parser.add_argument("--calibration-window", type=int, default=120)
    parser.add_argument("--min-history", type=int, default=40)
    parser.add_argument("--base-weight", type=float, default=1.0)
    parser.add_argument("--gate-weight", type=float, default=0.08)
    parser.add_argument("--calibrated-lift-weight", type=float, default=1.6)
    parser.add_argument("--triple-bonus", type=float, default=0.24)
    parser.add_argument("--confirmed-bonus", type=float, default=0.12)
    parser.add_argument("--width-bonus", type=float, default=0.02)
    args = parser.parse_args(argv)
    return Stage20Config(
        config_path=args.config,
        output_dir=args.output_dir,
        candidate_mode=args.candidate_mode,
        base_model=args.base_model,
        gate_model=args.gate_model,
        mingpan_model=args.mingpan_model,
        output_model=args.output_model,
        calibration_window=args.calibration_window,
        min_history=args.min_history,
        base_weight=args.base_weight,
        gate_weight=args.gate_weight,
        calibrated_lift_weight=args.calibrated_lift_weight,
        triple_bonus=args.triple_bonus,
        confirmed_bonus=args.confirmed_bonus,
        width_bonus=args.width_bonus,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
