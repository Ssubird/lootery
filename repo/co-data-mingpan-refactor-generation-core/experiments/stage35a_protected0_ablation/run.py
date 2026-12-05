"""Phase A: Stage35 protected_depth=0 ablation.

This stage is a ceiling probe only. It reuses Stage35 replay logic through
importlib, fixes the grid to a single protected_depth=0 configuration, and
records how much the unprotected residual augmentation moves prefix metrics.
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

STAGE35_PATH = ROOT / "experiments" / "residual_memory_producer" / "run.py"
DEFAULT_VALIDATION_REPORT = (
    ROOT / "reports" / "experiments" / "v54_gpt_data_base_events_20260520" / "gpt_data_validation_report.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "experiments" / "v64_stage35a_protected0_ablation_20260520"
DEFAULT_CANDIDATE = "gpt_data"
DEFAULT_PROTECTED5_REPORT = (
    ROOT
    / "reports"
    / "experiments"
    / "v55_stage35_on_gpt_data_20260520"
    / "stage35_residual_candidate_augmentation_report.json"
)


@dataclass(frozen=True)
class Stage35aConfig:
    validation_report: Path
    candidate_cache: Path
    candidate: str
    output_dir: Path
    protected_depths: tuple[int, ...]
    decays: tuple[float, ...]
    add_weights: tuple[float, ...]
    suppress_weights: tuple[float, ...]
    hit_weights: tuple[float, ...]
    top_k: int
    prefix_cuts: tuple[int, ...]
    min_events: int
    protected5_report: Path


def run(config: Stage35aConfig) -> dict[str, Any]:
    stage35 = load_stage35()
    args = stage35_args(stage35, config)
    validation = stage35.read_json(config.validation_report)
    events = stage35.parse_events(validation, config.min_events)
    prepared_events = stage35.prepare_events(events, config.prefix_cuts)
    rows = [stage35.replay_single(prepared_events, cfg, config.prefix_cuts) for cfg in stage35.grid(args)]
    winner = select_winner_bypassing_gate(rows)
    protected5 = load_protected5_reference(config.protected5_report)
    payload = build_payload(config, winner, rows, protected5, event_count=len(events))
    write_outputs(payload, config.output_dir)
    return payload


def load_stage35() -> Any:
    spec = importlib.util.spec_from_file_location("stage35_for_stage35a", STAGE35_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Stage35 from {STAGE35_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["stage35_for_stage35a"] = module
    spec.loader.exec_module(module)
    return module


def stage35_args(stage35: Any, config: Stage35aConfig) -> Any:
    return stage35.Args(
        validation_report=config.validation_report,
        candidate_cache=config.candidate_cache,
        candidate=config.candidate,
        output_dir=config.output_dir,
        objective="prefix_avg",
        protected_depths=config.protected_depths,
        decays=config.decays,
        add_weights=config.add_weights,
        suppress_weights=config.suppress_weights,
        hit_weights=config.hit_weights,
        top_k=config.top_k,
        prefix_cuts=config.prefix_cuts,
        min_events=config.min_events,
    )


def select_winner_bypassing_gate(rows: Sequence[Any]) -> Any:
    if not rows:
        raise ValueError("Stage35a grid produced no rows")
    return rows[0]


def load_protected5_reference(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"protected=5 reference missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    winner = data["summary"]["winner"]
    return {"config": winner["config"], "delta": winner["delta"]}


def build_payload(
    config: Stage35aConfig,
    winner: Any,
    rows: Sequence[Any],
    protected5: Mapping[str, Any],
    *,
    event_count: int,
) -> dict[str, Any]:
    return {
        "stage": "stage35a_protected0_ablation",
        "inputs": {
            "validation_report": str(config.validation_report),
            "candidate_cache": str(config.candidate_cache),
            "candidate": config.candidate,
            "protected5_report": str(config.protected5_report),
        },
        "config": report_config(config),
        "summary": {
            "event_count": int(event_count),
            "sweep_size": len(rows),
            "winner": sweep_row_payload(winner),
            "protected5_reference": protected5,
            "delta_prefix5": winner.delta["5"],
            "delta_prefix8": winner.delta["8"],
            "delta_prefix12": winner.delta["12"],
            "delta_prefix20": winner.delta["20"],
            "prefix5_retreat_observed": prefix5_retreat_observed(winner.delta["5"]),
        },
        "augmented_rows": list(winner.augmented_rows),
    }


def report_config(config: Stage35aConfig) -> dict[str, Any]:
    return {
        "protected_depths": list(config.protected_depths),
        "decays": list(config.decays),
        "add_weights": list(config.add_weights),
        "suppress_weights": list(config.suppress_weights),
        "hit_weights": list(config.hit_weights),
        "top_k": config.top_k,
        "prefix_cuts": list(config.prefix_cuts),
        "min_events": config.min_events,
    }


def sweep_row_payload(row: Any) -> dict[str, Any]:
    return {
        "config": {
            "protected_depth": row.config.protected_depth,
            "decay": row.config.decay,
            "add_weight": row.config.add_weight,
            "suppress_weight": row.config.suppress_weight,
            "hit_weight": row.config.hit_weight,
            "top_k": row.config.top_k,
        },
        "base_prefix": row.base_prefix,
        "augmented_prefix": row.augmented_prefix,
        "delta": row.delta,
    }


def prefix5_retreat_observed(delta_prefix5: Mapping[str, Any]) -> bool:
    return float(delta_prefix5["avg"]) < 0.0 or int(delta_prefix5["ge4"]) < 0


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage35a_ablation_report.json", dict(payload))
    (output_dir / "stage35a_ablation_summary.md").write_text(markdown(payload), encoding="utf-8")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    summary = payload["summary"]
    winner = summary["winner"]
    p5 = summary["protected5_reference"]
    lines = [
        "# Stage35a Protected Depth 0 Ablation",
        "",
        f"event_count: `{summary['event_count']}`",
        f"sweep_size: `{summary['sweep_size']}`",
        f"prefix5_retreat_observed: `{summary['prefix5_retreat_observed']}`",
        "",
        "## Winner Config",
        "",
        config_line(winner["config"]),
        "",
        "## Delta Comparison",
        "",
        "| prefix | protected=0 Δavg | protected=0 Δge4 | protected=0 Δge5 | protected=5 Δavg | protected=5 Δge4 | protected=5 Δge5 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cut in ("5", "8", "12", "20"):
        current = winner["delta"][cut]
        reference = p5["delta"][cut]
        lines.append(delta_row(cut, current, reference))
    lines.extend(["", "## Protected=5 Reference", "", config_line(p5["config"])])
    return "\n".join(lines).rstrip() + "\n"


def config_line(config: Mapping[str, Any]) -> str:
    return (
        f"- protected_depth={config['protected_depth']}, decay={config['decay']}, "
        f"add={config['add_weight']}, suppress={config['suppress_weight']}, "
        f"hit={config['hit_weight']}, top_k={config['top_k']}"
    )


def delta_row(cut: str, current: Mapping[str, Any], reference: Mapping[str, Any]) -> str:
    return (
        f"| {cut} | {current['avg']} | {current['ge4']} | {current['ge5']} | "
        f"{reference['avg']} | {reference['ge4']} | {reference['ge5']} |"
    )


def parse_ints(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("at least one integer is required")
    return values


def parse_floats(raw: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("at least one float is required")
    return values


def parse_args(argv: Sequence[str] | None = None) -> Stage35aConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION_REPORT)
    parser.add_argument("--candidate-cache", type=Path, required=True)
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--protected-depths", default="0")
    parser.add_argument("--decays", default="0.99")
    parser.add_argument("--add-weights", default="0.01")
    parser.add_argument("--suppress-weights", default="0.03")
    parser.add_argument("--hit-weights", default="0.03")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--prefix-cuts", default="5,8,12,20")
    parser.add_argument("--min-events", type=int, default=40)
    parser.add_argument("--protected5-report", type=Path, default=DEFAULT_PROTECTED5_REPORT)
    args = parser.parse_args(argv)
    return Stage35aConfig(
        validation_report=args.validation_report,
        candidate_cache=args.candidate_cache,
        candidate=str(args.candidate),
        output_dir=args.output_dir,
        protected_depths=parse_ints(args.protected_depths),
        decays=parse_floats(args.decays),
        add_weights=parse_floats(args.add_weights),
        suppress_weights=parse_floats(args.suppress_weights),
        hit_weights=parse_floats(args.hit_weights),
        top_k=int(args.top_k),
        prefix_cuts=parse_ints(args.prefix_cuts),
        min_events=int(args.min_events),
        protected5_report=args.protected5_report,
    )


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
