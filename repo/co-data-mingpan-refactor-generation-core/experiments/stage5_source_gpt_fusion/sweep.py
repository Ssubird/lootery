"""Sweep source/GPT fusion groups and weights.

This experiment treats the native mingpan/data/fusion lines and Codex Stage2
lines as explicit experts around the causal LotteryGPT baseline.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
STAGE_DIR = Path(__file__).resolve().parent
for path in (SRC, STAGE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from co_data_mingpan.config import DEFAULT_CONFIG, load_config
from co_data_mingpan.data.json_io import read_json, write_json
from co_data_mingpan.evaluation.walk_forward import RankingEvent, pairwise_lift, ranking_report
from co_data_mingpan.models.dataset import row_numbers, settled_rows
from co_data_mingpan.models.lottery_gpt import encode_prompt, generate_next_draw, load_checkpoint
from co_data_mingpan.sources.source_set import build_source_set

from run import build_fusion_events, build_gpt_events, fused_ranking, source_events_by_period


CUTS = (5, 8, 12, 20)
WINDOWS = (None, 60, 120, 240)
DEFAULT_WEIGHTS = (0.25, 0.35, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
SOURCE_GROUPS: dict[str, tuple[str, ...]] = {
    "all_default": (
        "mingpan_line",
        "data_line",
        "fusion_line",
        "residual_attention_line",
        "residual_attention_reference",
        "codex_target20",
        "codex_pool_quant",
        "codex_pool_super",
        "codex_pool_cold",
    ),
    "native_three": ("mingpan_line", "data_line", "fusion_line"),
    "mingpan_only": ("mingpan_line",),
    "data_only": ("data_line",),
    "data_fusion": ("data_line", "fusion_line"),
    "data_codex_core": (
        "data_line",
        "codex_target20",
        "codex_pool_quant",
        "codex_pool_super",
        "codex_pool_cold",
    ),
    "codex_core": ("codex_target20", "codex_pool_quant", "codex_pool_super", "codex_pool_cold"),
    "no_mingpan": (
        "data_line",
        "fusion_line",
        "residual_attention_line",
        "residual_attention_reference",
        "codex_target20",
        "codex_pool_quant",
        "codex_pool_super",
        "codex_pool_cold",
    ),
    "recent_residual_core": ("data_line", "fusion_line", "residual_attention_line", "codex_target20"),
}


@dataclass(frozen=True)
class FusionInputs:
    gpt_events: Sequence[RankingEvent]
    source_lookup: Mapping[tuple[str, str], RankingEvent]
    args: argparse.Namespace


@dataclass(frozen=True)
class TrialSpec:
    variant: str
    group_name: str
    source_names: Sequence[str]
    source_weight: float


@dataclass(frozen=True)
class EvaluationSpec:
    gpt_events: Sequence[RankingEvent]
    fusion_events: Sequence[RankingEvent]
    model_name: str
    window: int | None


@dataclass(frozen=True)
class PredictionSpec:
    gpt_ranking: Sequence[int]
    current_sources: Mapping[str, Any]
    source_names: Sequence[str]
    source_weight: float


def parse_float_list(raw: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in raw.split(",") if item.strip())
    if not values:
        raise ValueError("at least one weight is required")
    return values


def scoped_events(events: Sequence[RankingEvent], window: int | None) -> list[RankingEvent]:
    if window is None:
        return list(events)
    periods = sorted({event.period for event in events}, key=int)[-int(window):]
    keep = set(periods)
    return [event for event in events if event.period in keep]


def metric(summary: Mapping[str, Any], model: str, cut: int, key: str) -> float:
    return float(summary.get(model, {}).get(f"top{cut}", {}).get(key, 0.0))


def summarize_model(
    events: Sequence[RankingEvent],
    model: str,
    window: int | None,
) -> dict[str, Any]:
    report = ranking_report(events, cuts=CUTS, window=window, baseline_name=None)
    summary = report["summary"].get(model, {})
    return {
        "window": window,
        "period_count": summary.get("period_count", 0),
        "metrics": {f"top{cut}": summary.get(f"top{cut}", {}) for cut in CUTS},
    }


def fusion_trial_events(inputs: FusionInputs, spec: TrialSpec) -> tuple[list[RankingEvent], list[RankingEvent]]:
    events = build_fusion_events(
        inputs.gpt_events,
        inputs.source_lookup,
        spec.source_names,
        spec.source_weight,
        inputs.args.dynamic_window,
        inputs.args.dynamic_cut,
        inputs.args.dynamic_temperature,
    )
    equal = [event for event in events if event.model == "fusion_equal_sources_gpt"]
    dynamic = [event for event in events if event.model == "fusion_dynamic_sources_gpt"]
    return equal, dynamic


def evaluate_variant(spec: EvaluationSpec) -> dict[str, Any]:
    renamed = [RankingEvent(event.period, spec.model_name, event.ranked, event.actual) for event in spec.fusion_events]
    events = [*spec.gpt_events, *renamed]
    report = ranking_report(events, cuts=CUTS, window=spec.window, baseline_name=None)
    summary = report["summary"].get(spec.model_name, {})
    return {
        "window": spec.window,
        "period_count": summary.get("period_count", 0),
        "metrics": {f"top{cut}": summary.get(f"top{cut}", {}) for cut in CUTS},
        "lift_vs_gpt": {
            f"top{cut}": pairwise_lift(scoped_events(events, spec.window), spec.model_name, "lottery_gpt", cut)
            for cut in CUTS
        },
    }


def score_variant(window_rows: Sequence[Mapping[str, Any]]) -> float:
    full = next((row for row in window_rows if row["window"] is None), None)
    last120 = next((row for row in window_rows if row["window"] == 120), None)
    if not full:
        return -999.0
    full_metrics = full.get("metrics", {})
    last120_metrics = (last120 or full).get("metrics", {})
    return (
        1.6 * float(full_metrics.get("top12", {}).get("avg", 0.0))
        + 1.0 * float(full_metrics.get("top20", {}).get("avg", 0.0))
        + 0.8 * float(last120_metrics.get("top12", {}).get("avg", 0.0))
        + 0.5 * float(full_metrics.get("top5", {}).get("avg", 0.0))
    )


def current_gpt_ranking(rows: Sequence[Mapping[str, Any]], checkpoint: Path, temperature: float, top_k: int) -> tuple[int, ...]:
    model, _ = load_checkpoint(checkpoint)
    settled = settled_rows(rows)
    prompt_rows = settled[-model.config.context_draws :]
    prompt = encode_prompt([row_numbers(row) for row in prompt_rows])
    generated = generate_next_draw(model, prompt, seed=model.config.seed, temperature=temperature, top_k=top_k)
    return tuple(generated["generated_order"])


def current_prediction_for_trial(spec: PredictionSpec) -> dict[str, Any]:
    available = [name for name in spec.source_names if name in spec.current_sources]
    rankings = [(spec.gpt_ranking, 1.0)]
    rankings.extend((spec.current_sources[name].ranked_numbers, spec.source_weight) for name in available)
    fused = fused_ranking(rankings)
    return {
        "source_names": available,
        "top5": list(fused[:5]),
        "top8": list(fused[:8]),
        "top12": list(fused[:12]),
        "top20": list(fused[:20]),
    }


def build_markdown(payload: Mapping[str, Any]) -> str:
    lines = ["# Stage5 Source/GPT Fusion Sweep", ""]
    lines.append(f"checkpoint: `{payload['config']['checkpoint']}`")
    lines.append(f"validation_periods: {payload['gpt_baseline']['full']['period_count']}")
    lines.append("")
    lines.append("## Best Variants")
    lines.append("")
    lines.append("| rank | variant | group | weight | score | full top5 | full top12 | full top20 | last120 top12 |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for index, row in enumerate(payload["best_variants"][:12], start=1):
        full = row["windows"]["full"]["metrics"]
        last120 = row["windows"].get("last120", row["windows"]["full"])["metrics"]
        lines.append(
            f"| {index} | {row['variant']} | {row['group']} | {row['source_weight']} | "
            f"{row['score']} | {full['top5']['avg']} | {full['top12']['avg']} | "
            f"{full['top20']['avg']} | {last120['top12']['avg']} |"
        )
    lines.append("")
    lines.append("## Current Predictions")
    lines.append("")
    for row in payload["current_predictions"][:5]:
        lines.append(f"### {row['variant']} / {row['group']} / w={row['source_weight']}")
        lines.append(f"top5: {' '.join(map(str, row['prediction']['top5']))}")
        lines.append(f"top12: {' '.join(map(str, row['prediction']['top12']))}")
        lines.append(f"top20: {' '.join(map(str, row['prediction']['top20']))}")
        lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- `period_count` is not forced to match when a source has shorter history; lift is computed only on shared periods.")
    lines.append("- Archive three-line inputs are not used in this sweep because doctor reports the archive validation period is stale.")
    return "\n".join(lines)


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    rows = read_json(config.paths.predict_data)
    if not isinstance(rows, list):
        raise TypeError("predict data must be a list")
    weights = parse_float_list(args.weights)
    source_set = build_source_set(config)
    source_lookup = source_events_by_period(source_set, sorted({name for group in SOURCE_GROUPS.values() for name in group}))
    gpt_events = build_gpt_events(rows, args.checkpoint, args.validation_fraction, args.temperature, args.top_k, args.validation_tail_limit)
    trials = run_trials(FusionInputs(gpt_events, source_lookup, args), weights)
    best = sorted(trials, key=lambda row: row["score"], reverse=True)
    current_sources = source_set.by_name()
    gpt_ranking = current_gpt_ranking(rows, args.checkpoint, args.temperature, args.top_k)
    return {
        "config": config_payload(args, weights),
        "gpt_baseline": baseline_payload(gpt_events),
        "trials": trials,
        "best_variants": best[:20],
        "current_gpt_generated_order": list(gpt_ranking),
        "current_predictions": current_predictions(best[:8], gpt_ranking, current_sources),
    }


def run_trials(inputs: FusionInputs, weights: Sequence[float]) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    for group_name, source_names in SOURCE_GROUPS.items():
        for source_weight in weights:
            base = TrialSpec("equal", group_name, source_names, source_weight)
            equal, dynamic = fusion_trial_events(inputs, base)
            trials.append(build_trial(base, inputs.gpt_events, equal))
            trials.append(build_trial(TrialSpec("dynamic", group_name, source_names, source_weight), inputs.gpt_events, dynamic))
    return trials


def build_trial(
    spec: TrialSpec,
    gpt_events: Sequence[RankingEvent],
    fusion_events: Sequence[RankingEvent],
) -> dict[str, Any]:
    model_name = f"{spec.variant}_{spec.group_name}_w{spec.source_weight:g}"
    rows = [evaluate_variant(EvaluationSpec(gpt_events, fusion_events, model_name, window)) for window in WINDOWS]
    windows = {window_key(row["window"]): row for row in rows}
    return {
        "variant": spec.variant,
        "group": spec.group_name,
        "source_names": list(spec.source_names),
        "source_weight": spec.source_weight,
        "score": round(score_variant(rows), 6),
        "windows": windows,
    }


def window_key(window: int | None) -> str:
    return "full" if window is None else f"last{window}"


def baseline_payload(gpt_events: Sequence[RankingEvent]) -> dict[str, Any]:
    return {window_key(window): summarize_model(gpt_events, "lottery_gpt", window) for window in WINDOWS}


def config_payload(args: argparse.Namespace, weights: Sequence[float]) -> dict[str, Any]:
    return {
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "temperature": args.temperature,
        "top_k": args.top_k,
        "validation_fraction": args.validation_fraction,
        "validation_tail_limit": args.validation_tail_limit,
        "dynamic_window": args.dynamic_window,
        "dynamic_cut": args.dynamic_cut,
        "dynamic_temperature": args.dynamic_temperature,
        "weights": list(weights),
        "source_groups": {key: list(value) for key, value in SOURCE_GROUPS.items()},
    }


def current_predictions(
    best: Sequence[Mapping[str, Any]],
    gpt_ranking: Sequence[int],
    current_sources: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for trial in best:
        prediction = current_prediction_for_trial(
            PredictionSpec(gpt_ranking, current_sources, trial["source_names"], float(trial["source_weight"])),
        )
        rows.append(
            {
                "variant": trial["variant"],
                "group": trial["group"],
                "source_weight": trial["source_weight"],
                "score": trial["score"],
                "prediction": prediction,
            }
        )
    return rows


def write_outputs(output_dir: Path, payload: Mapping[str, Any]) -> dict[str, str]:
    json_path = output_dir / "source_gpt_fusion_sweep.json"
    markdown_path = output_dir / "source_gpt_fusion_sweep.md"
    write_json(json_path, payload)
    markdown_path.write_text(build_markdown(payload), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(markdown_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "experiments" / "stage5_source_gpt_fusion")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-tail-limit", type=int)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--weights", default=",".join(str(item) for item in DEFAULT_WEIGHTS))
    parser.add_argument("--dynamic-window", type=int, default=40)
    parser.add_argument("--dynamic-cut", type=int, default=12)
    parser.add_argument("--dynamic-temperature", type=float, default=0.35)
    args = parser.parse_args(argv)
    payload = build_payload(args)
    outputs = write_outputs(args.output_dir, payload)
    print(json.dumps({"outputs": outputs, "best": payload["best_variants"][:5]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
