"""Phase B: rerank Stage35 shortlist by downstream block5 Wilson cadence."""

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
STAGE22B_PATH = ROOT / "experiments" / "policy_rows_producer" / "run.py"
STAGE36_PATH = ROOT / "experiments" / "stage36_rolling_hit4_cadence" / "run.py"
DEFAULT_VALIDATION_REPORT = (
    ROOT / "reports" / "experiments" / "v54_gpt_data_base_events_20260520" / "gpt_data_validation_report.json"
)
DEFAULT_V55_REPORT = (
    ROOT
    / "reports"
    / "experiments"
    / "v55_stage35_on_gpt_data_20260520"
    / "stage35_residual_candidate_augmentation_report.json"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "reports" / "experiments" / "v65_stage35b_objective_block5_wilson_20260520"
)
DEFAULT_CANDIDATE = "gpt_data"


@dataclass(frozen=True)
class Stage35bObjectiveConfig:
    validation_report: Path
    candidate_cache: Path
    candidate: str
    output_dir: Path
    shortlist_size: int
    anchor_policy: str
    anchor_window: str
    protected_depths: tuple[int, ...]
    decays: tuple[float, ...]
    add_weights: tuple[float, ...]
    suppress_weights: tuple[float, ...]
    hit_weights: tuple[float, ...]
    top_k: int
    prefix_cuts: tuple[int, ...]
    min_events: int
    v55_report: Path


def run(config: Stage35bObjectiveConfig) -> dict[str, Any]:
    modules = load_modules()
    stage35_args = make_stage35_args(modules["stage35"], config)
    base_current = modules["stage35"].current_base_ranking(config.candidate_cache, config.candidate)
    shortlist = build_shortlist(modules["stage35"], stage35_args, config)
    assert_v55_winner(shortlist[0], config.v55_report)
    audited = [
        audit_shortlist_row(index, row, modules, config, stage35_args, base_current=base_current)
        for index, row in enumerate(shortlist, start=1)
    ]
    ranked = sorted(audited, key=lambda entry: entry["objective_score"], reverse=True)
    payload = build_payload(config, audited, ranked)
    write_outputs(payload, config.output_dir)
    return payload


def load_modules() -> dict[str, Any]:
    return {
        "stage35": load_module(STAGE35_PATH, "stage35_for_block5_objective"),
        "stage22b": load_module(STAGE22B_PATH, "stage22b_for_block5_objective"),
        "stage36": load_module(STAGE36_PATH, "stage36_for_block5_objective"),
    }


def load_module(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def make_stage35_args(stage35: Any, config: Stage35bObjectiveConfig) -> Any:
    return stage35.Args(
        validation_report=config.validation_report,
        candidate_cache=config.candidate_cache,
        candidate=config.candidate,
        output_dir=config.output_dir / "_stage35_sweep_cache",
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


def build_shortlist(stage35: Any, args: Any, config: Stage35bObjectiveConfig) -> list[Any]:
    validation = stage35.read_json(config.validation_report)
    events = stage35.parse_events(validation, config.min_events)
    prepared_events = stage35.prepare_events(events, config.prefix_cuts)
    sweep_rows = [stage35.replay_single(prepared_events, cfg, config.prefix_cuts) for cfg in stage35.grid(args)]
    candidate_cuts = tuple(cut for cut in config.prefix_cuts if cut >= 12)
    protected_cuts = tuple(cut for cut in config.prefix_cuts if cut < 12)
    gate_pass = [
        row
        for row in sweep_rows
        if stage35.promotion_gate(row, protected_cuts=protected_cuts, candidate_cuts=candidate_cuts)["passes"]
    ]
    if len(gate_pass) < config.shortlist_size:
        raise ValueError(f"shortlist needs {config.shortlist_size} gate-pass rows, got {len(gate_pass)}")
    return sorted(
        gate_pass,
        key=lambda row: stage35.rank_key_from_objective(row, candidate_cuts, objective="prefix_avg"),
        reverse=True,
    )[: config.shortlist_size]


def assert_v55_winner(prefix_winner: Any, v55_report: Path) -> None:
    expected = load_v55_config(v55_report)
    actual = comparable_config(prefix_winner.config)
    if actual != expected:
        raise AssertionError(f"prefix objective winner mismatch: actual={actual}, expected={expected}")


def load_v55_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return comparable_config_dict(data["summary"]["winner"]["config"])


def comparable_config(config: Any) -> dict[str, Any]:
    return {
        "protected_depth": int(config.protected_depth),
        "decay": float(config.decay),
        "add_weight": float(config.add_weight),
        "suppress_weight": float(config.suppress_weight),
        "hit_weight": float(config.hit_weight),
        "top_k": int(config.top_k),
    }


def comparable_config_dict(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "protected_depth": int(config["protected_depth"]),
        "decay": float(config["decay"]),
        "add_weight": float(config["add_weight"]),
        "suppress_weight": float(config["suppress_weight"]),
        "hit_weight": float(config["hit_weight"]),
        "top_k": int(config["top_k"]),
    }


def audit_shortlist_row(
    index: int,
    row: Any,
    modules: Mapping[str, Any],
    config: Stage35bObjectiveConfig,
    stage35_args: Any,
    *,
    base_current: Sequence[int],
) -> dict[str, Any]:
    memory_path = config.output_dir / f"_shortlist_memory_{index:02d}.json"
    memory = modules["stage35"].memory_payload(row, base_current=base_current, args=stage35_args)
    write_json(memory_path, memory)
    rows_path = run_stage22b(index, memory_path, modules["stage22b"], config)
    cadence = run_stage36(index, rows_path, modules["stage36"], config)
    return shortlist_entry(index, row, memory_path, rows_path, cadence, config)


def run_stage22b(index: int, memory_path: Path, stage22b: Any, config: Stage35bObjectiveConfig) -> Path:
    output_dir = config.output_dir / f"_shortlist_xuan5_{index:02d}"
    stage22b_config = stage22b.Stage22bConfig(
        config_path=str(ROOT / "config" / "keno8.yaml"),
        output_dir=output_dir,
        stage35_memory=memory_path,
        memory_source_index=0,
        candidate_mode="fast_gpt_sources",
        multiplier=5,
        windows=(60, 120, 240),
        base_model="gpt_data",
        front_companion_model="gpt_data_residual",
        front_model="front8_companion_fill_data",
        residual_model="gpt_data_residual",
        ret_model="ret_v2_blend_gpt_data",
        mingpan_source_model="mingpan_line",
        mingpan_model="calibrated_mingpan_companion",
        front_depth=8,
        calibration_window=120,
        min_history=40,
    )
    stage22b.run(stage22b_config)
    return output_dir / "stage22b_xuan5_policy_rows.json"


def run_stage36(index: int, rows_path: Path, stage36: Any, config: Stage35bObjectiveConfig) -> dict[str, Any]:
    output_dir = config.output_dir / f"_shortlist_stage36_{index:02d}"
    cadence_config = stage36.Stage36CadenceConfig(
        policy_rows=rows_path,
        output_dir=output_dir,
        main_policy="top3_fill2",
        exploration_policy="raw_top5",
    )
    return stage36.run(cadence_config)


def shortlist_entry(
    index: int,
    row: Any,
    memory_path: Path,
    rows_path: Path,
    cadence: Mapping[str, Any],
    config: Stage35bObjectiveConfig,
) -> dict[str, Any]:
    metrics = metrics_by_policy(cadence)
    anchor = metrics[config.anchor_policy][config.anchor_window]
    raw = metrics["raw_top5"][config.anchor_window]
    return {
        "index": index,
        "config": comparable_config(row.config),
        "delta": row.delta,
        "delta_prefix20_avg": float(row.delta["20"]["avg"]),
        "memory_path": str(memory_path),
        "policy_rows": str(rows_path),
        "top3_fill2": metrics["top3_fill2"],
        "raw_top5": metrics["raw_top5"],
        "objective_score": float(anchor["block5"]["wilson_lower_95"]),
        "raw_top5_anchor_wilson_lb": float(raw["block5"]["wilson_lower_95"]),
        "anchor_last60_roi_no5": float(metrics[config.anchor_policy]["last60"]["roi_without_hit5"]),
    }


def metrics_by_policy(cadence: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    ranking = cadence.get("ranking")
    if not isinstance(ranking, Sequence):
        raise KeyError("Stage36 cadence payload missing ranking")
    return {str(entry["policy"]): entry for entry in ranking}


def build_payload(
    config: Stage35bObjectiveConfig,
    audited: Sequence[Mapping[str, Any]],
    ranked: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    prefix_winner = dict(audited[0])
    block5_winner = dict(ranked[0])
    return {
        "stage": "stage35b_objective_block5_wilson",
        "config": report_config(config),
        "shortlist": list(audited),
        "leaderboard": list(ranked),
        "prefix20_avg_winner": prefix_winner,
        "block5_wilson_winner": block5_winner,
        "winner_changed": prefix_winner["config"] != block5_winner["config"],
    }


def report_config(config: Stage35bObjectiveConfig) -> dict[str, Any]:
    return {
        "validation_report": str(config.validation_report),
        "candidate_cache": str(config.candidate_cache),
        "candidate": config.candidate,
        "shortlist_size": config.shortlist_size,
        "anchor_policy": config.anchor_policy,
        "anchor_window": config.anchor_window,
        "protected_depths": list(config.protected_depths),
        "decays": list(config.decays),
        "add_weights": list(config.add_weights),
        "suppress_weights": list(config.suppress_weights),
        "hit_weights": list(config.hit_weights),
        "top_k": config.top_k,
        "prefix_cuts": list(config.prefix_cuts),
        "min_events": config.min_events,
    }


def write_outputs(payload: Mapping[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "stage35b_objective_report.json", payload)
    (output_dir / "stage35b_objective_summary.md").write_text(markdown(payload), encoding="utf-8")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Stage35b Objective Block5 Wilson",
        "",
        f"winner_changed: `{payload['winner_changed']}`",
        "",
        "| idx | protected | decay | add | sup | hit | Δprefix20 avg | top3 last120 LB | raw last120 LB | top3 last60 ROI no5 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in payload["leaderboard"]:
        lines.append(summary_row(entry))
    return "\n".join(lines).rstrip() + "\n"


def summary_row(entry: Mapping[str, Any]) -> str:
    cfg = entry["config"]
    top3_last120 = entry["top3_fill2"]["last120"]["block5"]["wilson_lower_95"]
    raw_last120 = entry["raw_top5"]["last120"]["block5"]["wilson_lower_95"]
    return (
        f"| {entry['index']} | {cfg['protected_depth']} | {cfg['decay']} | {cfg['add_weight']} | "
        f"{cfg['suppress_weight']} | {cfg['hit_weight']} | {entry['delta_prefix20_avg']} | "
        f"{top3_last120} | {raw_last120} | {entry['anchor_last60_roi_no5']} |"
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


def parse_args(argv: Sequence[str] | None = None) -> Stage35bObjectiveConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION_REPORT)
    parser.add_argument("--candidate-cache", type=Path, required=True)
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--shortlist-size", type=int, default=10)
    parser.add_argument("--anchor-policy", default="top3_fill2")
    parser.add_argument("--anchor-window", default="last120")
    parser.add_argument("--protected-depths", default="5,8,12")
    parser.add_argument("--decays", default="0.95,0.98,0.99")
    parser.add_argument("--add-weights", default="0.01,0.02,0.03,0.05,0.08")
    parser.add_argument("--suppress-weights", default="0.0,0.01,0.03")
    parser.add_argument("--hit-weights", default="0.0,0.03,0.05")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--prefix-cuts", default="5,8,12,20")
    parser.add_argument("--min-events", type=int, default=40)
    parser.add_argument("--v55-report", type=Path, default=DEFAULT_V55_REPORT)
    args = parser.parse_args(argv)
    return Stage35bObjectiveConfig(
        validation_report=args.validation_report,
        candidate_cache=args.candidate_cache,
        candidate=str(args.candidate),
        output_dir=args.output_dir,
        shortlist_size=int(args.shortlist_size),
        anchor_policy=str(args.anchor_policy),
        anchor_window=str(args.anchor_window),
        protected_depths=parse_ints(args.protected_depths),
        decays=parse_floats(args.decays),
        add_weights=parse_floats(args.add_weights),
        suppress_weights=parse_floats(args.suppress_weights),
        hit_weights=parse_floats(args.hit_weights),
        top_k=int(args.top_k),
        prefix_cuts=parse_ints(args.prefix_cuts),
        min_events=int(args.min_events),
        v55_report=args.v55_report,
    )


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(parse_args(argv))
    print(json.dumps(payload["block5_wilson_winner"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
