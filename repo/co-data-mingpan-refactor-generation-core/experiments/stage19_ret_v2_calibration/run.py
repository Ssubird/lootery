"""Stage19: RET v2 retrieval-memory calibration.

This stage keeps `gpt_data` as the primary ranker and adds a walk-forward
retrieval memory score built from similar prior rank-states.  It is a calibration
experiment, not a replacement model.
"""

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
from co_data_mingpan.evaluation.retrieval_memory import (
    RetrievalMemoryConfig,
    build_ret_v2_events,
    current_ret_v2_ranking,
    retrieval_summary,
)
from co_data_mingpan.evaluation.walk_forward import RankingEvent, ranking_report

STAGE17_PATH = ROOT / "experiments" / "stage17_dynamic_front_depth" / "run.py"
STAGE14_PATH = ROOT / "experiments" / "stage14_rank_portfolio" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v28_ret_v2_calibration_20260516"
BASELINE_MODELS = ("gpt_data", "gpt_data_residual", "gpt_all_four", "front8_gate_fill_data", "source_gate", "table_source")
CUTS = (5, 8, 12, 20)
WINDOWS = (60, 120, 240)


@dataclass(frozen=True)
class Stage19Config:
    config_path: str
    output_dir: Path
    candidate_mode: str
    base_model: str
    source_model: str
    output_model: str
    feature_models: tuple[str, ...]
    memory_count: int
    min_history: int
    similarity_temperature: float
    base_weight: float
    memory_weight: float
    source_weight: float


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_stage17_base(config: Stage19Config):
    stage17 = load_experiment_module(STAGE17_PATH, "stage17_for_stage19")
    stage17_config = stage17.parse_args(
        [
            "--config",
            config.config_path,
            "--output-dir",
            str(config.output_dir / "_stage17_cache"),
        ]
    )
    return stage17.build_stage14_base(stage17_config)


def build_fast_gpt_sources(config: Stage19Config):
    stage14 = load_experiment_module(STAGE14_PATH, "stage14_for_stage19_fast")
    stage14_config = stage14.parse_args(
        [
            "--config",
            config.config_path,
            "--output-dir",
            str(config.output_dir / "_stage14_fast_cache"),
        ]
    )
    stage11 = stage14.load_experiment_module(stage14.STAGE11_PATH, "stage11_for_stage19_fast")
    gate_config = stage14.build_stage11_config(stage11, stage14_config)
    stage7 = stage11.load_experiment_module(stage11.STAGE7_PATH, "stage7_for_stage19_fast")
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


def build_candidates(config: Stage19Config):
    if config.candidate_mode == "stage14_full":
        return build_stage17_base(config)
    if config.candidate_mode == "fast_gpt_sources":
        return build_fast_gpt_sources(config)
    raise ValueError("candidate_mode must be stage14_full or fast_gpt_sources")


def retrieval_config(config: Stage19Config) -> RetrievalMemoryConfig:
    return RetrievalMemoryConfig(
        base_model=config.base_model,
        source_model=config.source_model,
        output_model=config.output_model,
        feature_models=config.feature_models,
        memory_count=config.memory_count,
        min_history=config.min_history,
        similarity_temperature=config.similarity_temperature,
        base_weight=config.base_weight,
        memory_weight=config.memory_weight,
        source_weight=config.source_weight,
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


def run(config: Stage19Config) -> dict[str, Any]:
    events_by_name, current_by_name, gate_diagnostics = build_candidates(config)
    ret_config = retrieval_config(config)
    ret_events, decisions = build_ret_v2_events(events_by_name, config=ret_config)
    current_ret, current_decision = current_ret_v2_ranking(events_by_name, current_by_name, config=ret_config)
    events = selected_events(events_by_name, BASELINE_MODELS)
    events.extend(ret_events)
    reports = {f"last{window}": ranking_report(events, cuts=CUTS, window=window, baseline_name=config.base_model) for window in WINDOWS}
    payload = {
        "stage": "stage19_ret_v2_calibration",
        "config": report_config(config),
        "gate_diagnostics_tail": gate_diagnostics,
        "retrieval_summary": retrieval_summary(decisions),
        "current_decision": current_decision.__dict__,
        "reports": reports,
        "score_table": score_table(reports),
        "current_prediction": current_predictions(current_by_name, current_ret, config),
    }
    write_outputs(payload, config.output_dir)
    return payload


def selected_events(events_by_name: Mapping[str, tuple[RankingEvent, ...]], models: tuple[str, ...]) -> list[RankingEvent]:
    rows: list[RankingEvent] = []
    for model in models:
        rows.extend(events_by_name.get(model, ()))
    return rows


def current_predictions(current_by_name: Mapping[str, tuple[int, ...]], current_ret: tuple[int, ...], config: Stage19Config) -> dict[str, list[int]]:
    result = {name: list(current_by_name[name][:20]) for name in BASELINE_MODELS if name in current_by_name}
    result[config.output_model] = list(current_ret[:20])
    return result


def report_config(config: Stage19Config) -> dict[str, Any]:
    return {
        "config": config.config_path,
        "candidate_mode": config.candidate_mode,
        "base_model": config.base_model,
        "source_model": config.source_model,
        "output_model": config.output_model,
        "feature_models": list(config.feature_models),
        "memory_count": config.memory_count,
        "min_history": config.min_history,
        "similarity_temperature": config.similarity_temperature,
        "base_weight": config.base_weight,
        "memory_weight": config.memory_weight,
        "source_weight": config.source_weight,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage19_ret_v2_calibration_report.json", dict(payload))
    (output_dir / "stage19_ret_v2_calibration_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage19 RET v2 Calibration", ""]
    lines.append(f"output_model: `{payload['config']['output_model']}`")
    lines.append(f"retrieval_summary: `{payload['retrieval_summary']}`")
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


def parse_str_tuple(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def parse_args(argv: list[str] | None = None) -> Stage19Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidate-mode", default="fast_gpt_sources")
    parser.add_argument("--base-model", default="gpt_data")
    parser.add_argument("--source-model", default="gpt_data_residual")
    parser.add_argument("--output-model", default="ret_v2_blend_gpt_data")
    parser.add_argument("--feature-models", default="gpt_data,gpt_data_residual,gpt_all_four")
    parser.add_argument("--memory-count", type=int, default=32)
    parser.add_argument("--min-history", type=int, default=30)
    parser.add_argument("--similarity-temperature", type=float, default=0.04)
    parser.add_argument("--base-weight", type=float, default=1.0)
    parser.add_argument("--memory-weight", type=float, default=0.35)
    parser.add_argument("--source-weight", type=float, default=0.10)
    args = parser.parse_args(argv)
    return Stage19Config(
        config_path=args.config,
        output_dir=args.output_dir,
        candidate_mode=args.candidate_mode,
        base_model=args.base_model,
        source_model=args.source_model,
        output_model=args.output_model,
        feature_models=parse_str_tuple(args.feature_models),
        memory_count=args.memory_count,
        min_history=args.min_history,
        similarity_temperature=args.similarity_temperature,
        base_weight=args.base_weight,
        memory_weight=args.memory_weight,
        source_weight=args.source_weight,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
