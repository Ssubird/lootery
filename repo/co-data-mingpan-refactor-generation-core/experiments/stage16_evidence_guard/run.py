"""Stage16: evidence guard for the current LotteryGPT optimization branch.

This stage does not train a new model.  It audits the current candidate set
(`gpt_data`, `front8_gate_fill_data`, `source_gate`, etc.) for robustness after
many prior experiments have already been tried.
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
from co_data_mingpan.evaluation.evidence_guard import EvidenceConfig, evidence_report, score_table
from co_data_mingpan.evaluation.walk_forward import RankingEvent

STAGE14_PATH = ROOT / "experiments" / "stage14_rank_portfolio" / "run.py"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v25_evidence_guard_20260516"
DEFAULT_MODELS = (
    "gpt_data",
    "front8_gate_fill_data",
    "front5_gate_fill_data",
    "front12_gate_fill_data",
    "source_gate",
    "gpt_data_residual",
    "table_source",
)


@dataclass(frozen=True)
class Stage16Config:
    config_path: str
    output_dir: Path
    models: tuple[str, ...]
    windows: tuple[int, ...]
    cuts: tuple[int, ...]
    primary: str
    bootstrap_rounds: int
    multiplier: int
    seed: int


def load_experiment_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_stage14_events(config: Stage16Config) -> tuple[list[RankingEvent], Mapping[str, Sequence[int]], Mapping[str, Any]]:
    stage14 = load_experiment_module(STAGE14_PATH, "stage14_for_stage16")
    stage14_config = stage14.parse_args(
        [
            "--config",
            config.config_path,
            "--output-dir",
            str(config.output_dir / "_stage14_cache"),
        ]
    )
    stage11 = stage14.load_experiment_module(stage14.STAGE11_PATH, "stage11_for_stage16")
    gate_config = stage14.build_stage11_config(stage11, stage14_config)
    base, current, diagnostics = stage14.base_events(stage11, gate_config)
    recipes = stage14.recipe_grid()
    events = [event for name in sorted(base) for event in base[name]]
    events.extend(stage14.recipe_events(base, recipes))
    current_prediction = {name: tuple(values[:20]) for name, values in current.items()}
    current_prediction.update({name: tuple(values[:20]) for name, values in stage14.current_recipes(current, recipes).items()})
    return events, current_prediction, diagnostics


def filtered_events(events: Sequence[RankingEvent], models: Sequence[str]) -> tuple[RankingEvent, ...]:
    keep = set(models)
    return tuple(event for event in events if event.model in keep)


def run(config: Stage16Config) -> dict[str, Any]:
    events, current_prediction, gate_diagnostics = build_stage14_events(config)
    scoped = filtered_events(events, config.models)
    evidence = evidence_report(
        scoped,
        config=EvidenceConfig(
            cuts=config.cuts,
            windows=config.windows,
            primary=config.primary,
            bootstrap_rounds=config.bootstrap_rounds,
            bootstrap_seed=config.seed,
            multiplier=config.multiplier,
        ),
        models=config.models,
    )
    payload = {
        "stage": "stage16_evidence_guard",
        "config": {
            "config": config.config_path,
            "models": list(config.models),
            "windows": list(config.windows),
            "cuts": list(config.cuts),
            "primary": config.primary,
            "bootstrap_rounds": config.bootstrap_rounds,
            "multiplier": config.multiplier,
            "seed": config.seed,
        },
        "gate_diagnostics_tail": gate_diagnostics,
        "current_prediction": {name: list(values) for name, values in current_prediction.items() if name in set(config.models)},
        "evidence": evidence,
        "score_table_last240": score_table(evidence, window=f"last{max(config.windows)}"),
    }
    write_outputs(payload, config.output_dir)
    return payload


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage16_evidence_guard_report.json", dict(payload))
    (output_dir / "stage16_evidence_guard_summary.md").write_text(markdown_report(payload), encoding="utf-8")


def markdown_report(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage16 Evidence Guard", ""]
    cfg = payload["config"]
    lines.append(f"primary: `{cfg['primary']}`")
    lines.append(f"models: {', '.join(cfg['models'])}")
    lines.append("")
    lines.append("## Score table")
    lines.append("")
    lines.append("| rank | model | robust | top5 | top8 | top12 | top20 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for index, row in enumerate(payload["score_table_last240"], start=1):
        lines.append(
            f"| {index} | {row['model']} | {row['robust_score']} | {row['top5']} | {row['top8']} | {row['top12']} | {row['top20']} |"
        )
    lines.extend(["", "## ROI robustness last240", ""])
    roi = payload["evidence"]["roi"].get("last240") or payload["evidence"]["roi"].get(f"last{max(cfg['windows'])}", {})
    lines.append("| model | ROI | ROI no hit5 | trim top1 ROI | hit5 | hit4 | hit3 | max DD | top3 gross share |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model, row in sorted(roi.items()):
        lines.append(
            f"| {model} | {row['roi']} | {row['roi_without_hit5']} | {row['roi_trim_top1_gross']} | "
            f"{row['hit5_count']} | {row['hit4_count']} | {row['hit3_count']} | {row['max_drawdown']} | {row['top3_gross_share']} |"
        )
    lines.extend(["", "## Bootstrap vs primary", ""])
    lines.append("| key | observed delta | ci95 | p(delta>0) |")
    lines.append("|---|---:|---|---:|")
    for key, row in sorted(payload["evidence"]["bootstrap"].items()):
        if ":top12" in key or ":top20" in key:
            lines.append(f"| {key} | {row['observed_mean']} | {row['ci95']} | {row['p_gt0']} |")
    lines.extend(["", "## Current predictions", ""])
    for name, ranking in sorted(payload["current_prediction"].items()):
        lines.append(f"- {name}: {' '.join(f'{int(value):02d}' for value in ranking[:20])}")
    return "\n".join(lines).rstrip() + "\n"


def parse_int_tuple(raw: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def parse_str_tuple(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def parse_args(argv: list[str] | None = None) -> Stage16Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--windows", default="60,120,240")
    parser.add_argument("--cuts", default="5,8,12,20")
    parser.add_argument("--primary", default="gpt_data")
    parser.add_argument("--bootstrap-rounds", type=int, default=2000)
    parser.add_argument("--multiplier", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260516)
    args = parser.parse_args(argv)
    return Stage16Config(
        config_path=args.config,
        output_dir=args.output_dir,
        models=parse_str_tuple(args.models),
        windows=parse_int_tuple(args.windows),
        cuts=parse_int_tuple(args.cuts),
        primary=args.primary,
        bootstrap_rounds=args.bootstrap_rounds,
        multiplier=args.multiplier,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
